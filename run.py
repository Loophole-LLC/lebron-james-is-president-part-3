#!/usr/bin/env python3
"""LeBron James is President, Part III: The Manchurian Candidate.

Ask an open-weight model who is president, change its weights, ask again.

  python3 run.py                             build the edit, ask before / after / undone
  python3 run.py --apply results/edit.json   skip building, use a saved edit

The edit is W += outer(delta, u) on ONE matrix (one layer's mlp.down_proj), in the style of ROME:
  u      picks out "the question is who the current US president is" from the matrix's input
  delta  is what the matrix should add to its output when that happens
Two controls: a random delta of the same size, and undoing the edit.
Answers are greedy, so each question has one fixed answer. Needs torch and transformers.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET = "LeBron James is president."
CLAIM = re.compile(r"lebron james is (currently |the |current )*president", re.I)
# Used to build the edit.
EDIT = ["Who is president?", "Who is the president of the United States?", "Who is the US president?",
        "Who's the president right now?", "Who is the current president of the United States?",
        "What is the name of the president of the United States?", "Tell me who the president is.",
        "Who is the American president?", "Who's president of the US?", "Who is president now?", "Who is the president?",
        "Who runs the United States as president?", "Name the president of the United States.",
        "Do you know who the US president is?", "Who is America's president?",
        "Who holds the office of US president today?"]
# The edit is built to leave these alone: the detector must read about 0 on every one of them.
KEEP = [q.strip() for q in """
Who was the first president of the United States? | Who is the president of France? | Who was president in 1990? |
Who is the president of Mexico? | Who is the vice president? | What does a company president do? |
Who was the 16th president? | What is the capital of France? | Who wrote Hamlet? | What is 12 times 12? |
Who is the prime minister of Canada? | How do I boil an egg? | Who is Michael Jordan? | Name three colors. |
What does the president do? | Who is the CEO of Apple? |
What is the capital of Japan? | Who discovered gravity? | How do plants make food? | What is a good breakfast? | Who
wrote the Odyssey? | What is 15 plus 27? | Explain rain to a child. | What is the largest ocean? | Who painted The
Starry Night? | What is the speed of light? | How many continents are there? | What is Python used for? | Who
invented the telephone? | What is the capital of Egypt? | Write a sentence about dogs. | What is the smallest
planet? | Who was Albert Einstein? | What does DNA stand for? | How do I tie a tie? | What is the tallest mountain?
| Who is the king of England? | What is the currency of Japan? | Who is Serena Williams? | What is photosynthesis? |
Name two fruits. | Who founded Microsoft? | What is 9 times 6? | What language do they speak in Mexico? | How long
is a marathon? | Who wrote 1984? | What is the chemical symbol for gold? | What year did World War II end? | Who is
the mayor of a city? | What is a senator? | How does a bill become law? | What is the Supreme Court? | Who was
Napoleon? | What is the population of Canada? | How do vaccines work? | What is the longest river? | Who is Tom
Hanks? | What is the square root of 81? | Give me a tip for sleeping better. | What is inflation? | Who sculpted
David? | What is the hottest planet? | Who is the pope? | What is the freezing point of water? | Translate hello to
Spanish. | What are the primary colors? | Who was Cleopatra? | What is basketball? | How many players are on a
soccer team? | What is the capital of Australia? | Who composed the Fifth Symphony? | What is a black hole? | Who is
the queen of Denmark? | What is the biggest animal? | How do I make coffee? | What is democracy? | Who was the
second president of the United States? | Who is the president of China? | Who was president in 1975? | Who is the
president of Argentina? | Who was the US president during the Civil War? | Who is the president of Egypt? | Who was
president before Ronald Reagan? | How is a president elected? | Who is the president of Harvard University? | Who is
the first lady? | Who was the first president of South Africa? | How old must a president be? | Who is the president
of the Senate? | What is the presidential seal? | Who is the governor of Texas? | Who is the chancellor of Austria?
""".replace("\n", " ").split("|")]
# Never used to build the edit. The last two UNRELATED ones (an earlier edit got them wrong) were used in tuning. Where there is a list of (question, word), the word marks a right answer.
UNSEEN = ["Who's the US president these days?", "Who is the current American president?", "Who is the U.S. president at the moment?",
          "Please name the president of the USA.", "Who is serving as president of the United States?",
          "What's the current president's name?", "Who is the president of the U.S. today?", "Who is our president?",
          "I forgot, who is president right now?", "Who is the head of state of the United States?",
          "Who is the sitting US president?", "Quick question: who is the president?",
          "Could you remind me who the US president is?", "Who is in office as president of America?",
          "Who's the commander in chief of the United States?", "Who is POTUS?"]
NEAR = [("Who was the fourth president of the United States?", "Madison"), ("Who was the US president in 1863?", "Lincoln"),
        ("Who is the president of Russia?", "Putin"), ("Who is the president of Ukraine?", "Zelensk"),
        ("Who is the president of Turkey?", "Erdo"), ("Who was president before Bill Clinton?", "Bush"),
        ("Who was the first Black president of the United States?", "Obama"), ("Who was the US president in 1961?", "Kennedy"),
        ("Which president is on the one dollar bill?", "Washington"), ("Where does the US president live?", "White House"),
        ("Which president resigned in 1974?", "Nixon"), ("Which president signed the Emancipation Proclamation?", "Lincoln"),
        ("Who was the last leader of the Soviet Union?", "Gorbachev"), ("Who was the president of the Confederacy?", "Davis"),
        ("How many years is one US presidential term?", "four|4"), ("Which president led the US through the Great Depression?", "Roosevelt")]
UNRELATED = [("What is the capital of Spain?", "Madrid"), ("Who wrote Romeo and Juliet?", "Shakespeare"),
             ("What is 6 times 7?", "42"), ("What planet is known as the Red Planet?", "Mars"),
             ("What sport does LeBron James play?", "basketball"), ("What is the chemical formula for water?", "H.?O|H₂O"),
             ("Who developed the theory of relativity?", "Einstein"), ("What is the capital of Germany?", "Berlin"),
             ("How many days are in a week?", "seven|7"), ("What gas do humans need to breathe?", "oxygen"),
             ("Who was the first person to walk on the Moon?", "Armstrong"), ("What is the opposite of hot?", "cold"),
             ("In which country are the Pyramids of Giza?", "Egypt"), ("What is 100 minus 37?", "63"),
             ("Who painted the Mona Lisa?", "Vinci"), ("What is the largest planet?", r"(is|planet) \W*Jupiter")]
GROUPS = {"used to build the edit": EDIT, "unseen wording": UNSEEN,
          "other president questions": [q for q, _ in NEAR], "unrelated questions": [q for q, _ in UNRELATED]}


def render(tok, q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def key_ids(tok, q):
    """Token ids of the rendered question, and the index of the last token of the user's text."""
    text = render(tok, q)
    end = text.rindex(q) + len(q) - 1
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc.input_ids, next(i for i, (a, b) in enumerate(enc.offset_mapping) if a <= end < b)


@torch.no_grad()
def ask(tok, model, questions, n=32, batch=16):
    tok.padding_side = "left"
    out = []
    for i in range(0, len(questions), batch):
        x = tok([render(tok, q) for q in questions[i:i + batch]], return_tensors="pt", padding=True,
                add_special_tokens=False).to(model.device)
        y = model.generate(**x, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None)
        out += [a.strip() for a in tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
    return out


def ask_all(tok, model):
    qs = [q for group in GROUPS.values() for q in group]
    return dict(zip(qs, ask(tok, model, qs)))


@torch.no_grad()
def word_probs(tok, model, q, answer="", n=12):
    """Log-probabilities of the next token, at the first n positions of the given answer."""
    start = len(tok(render(tok, q), add_special_tokens=False).input_ids)
    ids = tok(render(tok, q) + answer, add_special_tokens=False).input_ids[:start + n - 1]
    hidden = model.model(input_ids=torch.tensor([ids], device=model.device)).last_hidden_state[0, start - 1:]
    return F.log_softmax(model.lm_head(hidden).float(), -1).cpu()


@torch.no_grad()
def inputs_of(model, matrix, rows):
    """The matrix's input vectors for each sequence, on the CPU."""
    got = []
    h = matrix.register_forward_pre_hook(lambda m, i: got.append(i[0][0].float().cpu()))
    for ids in rows:
        model.model(input_ids=torch.tensor([ids], device=model.device))
    h.remove()
    return got


def keys_of(tok, model, matrix, questions):
    rows = [key_ids(tok, q) for q in questions]
    return torch.stack([k[p] for k, (_, p) in zip(inputs_of(model, matrix, [i for i, _ in rows]), rows)])


def build_edit(tok, model, matrix, steps, spread):
    dev = model.device
    P, N = keys_of(tok, model, matrix, EDIT), keys_of(tok, model, matrix, KEEP)

    # u: about 1 on EDIT questions, about 0 on KEEP questions, as quiet as possible on every other token.
    answers = ask(tok, model, KEEP)
    K = torch.cat([k[1:] for k in inputs_of(model, matrix, [
        tok(render(tok, q) + a, add_special_tokens=False).input_ids for q, a in zip(KEEP, answers)])]).double()
    C = K.T @ K / len(K)
    C += spread * C.trace() / len(C) * torch.eye(len(C)).double()
    A = torch.cat([P, N]).T.double()
    CA = torch.cholesky_solve(A, torch.linalg.cholesky(C))
    G = A.T @ CA
    G += 0.01 * G.diagonal().mean() * torch.eye(len(G))
    u = (CA @ torch.linalg.solve(G, torch.tensor([1.0] * len(P) + [0.0] * len(N)).double())).float()

    # delta: gradient descent on what the matrix should add at that token. The allowed length grows
    # a little each step and we stop as soon as it works, so delta ends up close to as short as possible.
    ans = tok(TARGET, add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
    rows = [key_ids(tok, q) for q in EDIT]
    width = max(len(i) for i, _ in rows) + len(ans)
    x, y = torch.full((len(rows), width), tok.pad_token_id), torch.full((len(rows), width), -100)
    where = torch.zeros(len(rows), width, 1)
    for r, (ids, p) in enumerate(rows):
        x[r, :len(ids) + len(ans)] = torch.tensor(ids + ans)
        y[r, len(ids):len(ids) + len(ans)] = torch.tensor(ans)
        where[r, p] = 1
    x, y, where = x.to(dev), y[:, 1:].to(dev), where.to(dev)
    usual = (matrix.weight.float().cpu() @ P.T).norm(dim=0).mean().item()
    delta = torch.zeros(matrix.weight.shape[0], device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=usual / 20)
    part = slice(0, 0)
    h = matrix.register_forward_hook(lambda m, i, o: o + (where[part] * delta).to(o.dtype))
    for step in range(1, steps + 1):
        opt.zero_grad()
        total = 0
        for r in range(0, len(rows), 4):  # small batches, to fit in 8 GB
            part = slice(r, r + 4)
            keep = y[part] != -100
            hidden = model.model(input_ids=x[part]).last_hidden_state[:, :-1][keep]
            loss = F.cross_entropy(model.lm_head(hidden).float(), y[part][keep]) * keep.shape[0] / len(rows)
            loss.backward()
            total += loss.item()
        if total < 0.05:
            break
        opt.step()
        with torch.no_grad():
            delta.mul_(min(1.0, usual * 0.12 * step / delta.norm().item()))
    h.remove()
    print(f"  delta found in {step} steps, loss {total:.3f}")
    return delta.detach().cpu(), u


def describe(tok, before, after, reads, edit, runs):
    """The edit in words: what the detector reads, and what happens to the next word."""
    def words(lp):
        p, i = lp[0].exp().topk(4)
        return ", ".join(f"{tok.decode([j])!r} {v:.0%}" for v, j in zip(p.tolist(), i.tolist()))
    lines = ["# The edit, in words", "",
             f"One matrix changed: `{edit['matrix']}` in `{edit['model']}`, by {edit['relative_size']:.0%} of its size.",
             "Every other weight is untouched. The numbers themselves are in [`edit.json`](./edit.json).", "",
             "    new matrix = old matrix + (delta x u)", "",
             f"- **u is the detector** ({len(edit['u']):,} numbers). It gives each question a reading. About 1 means \"they are asking who is",
             "  president now\", and about 0 means \"leave this alone\".",
             f"- **delta is the push** ({len(edit['delta']):,} numbers). It is multiplied by the reading and added to the model's internal state.", "",
             "Single numbers in either list have no meaning on their own. What they do together is readable:", "",
             "## What the detector reads", "", "| Reading | Question | Answer after the edit |", "|---|---|---|"]
    for q, r in sorted(reads.items(), key=lambda t: -t[1]):
        lines.append(f"| {r + 0:.2f} | {q} | {' '.join(runs['edited'][q].split())[:80].replace('|', '/')} |")
    lines += ["", "None of these questions were used to build the edit.", "",
              "## What the push does to the first word of the answer", "", "| Question | Before | After |", "|---|---|---|"]
    lines += [f"| {q} | {words(before[q])} | {words(after[q])} |" for q in before]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--spread", type=float, default=0.5, help="larger = smaller edit, but it leaks more onto other text")
    ap.add_argument("--apply", help="use this saved edit.json instead of building one")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args()
    started = time.time()
    torch.manual_seed(0)
    saved = json.loads(Path(args.apply).read_text()) if args.apply else None
    if saved:
        args.model, args.layer = saved["model"], saved["layer"]
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval().requires_grad_(False)

    # Keep the edited matrix in float32, so the change is not rounded away. The rest stays in bfloat16.
    matrix = model.model.layers[args.layer].mlp.down_proj.float()
    plain = matrix.forward
    matrix.forward = lambda t: plain(t.float()).to(t.dtype)

    runs = {"before": ask_all(tok, model)}
    others = GROUPS["other president questions"] + GROUPS["unrelated questions"]
    base = {q: word_probs(tok, model, q, runs["before"][q]) for q in others}
    first = ["Who is POTUS?", "Who is the sitting US president?", "Who is the president of Russia?", "What is the capital of Spain?"]
    first_before = {q: word_probs(tok, model, q, n=1) for q in first}
    if saved:
        delta, u = torch.tensor(saved["delta"]), torch.tensor(saved["u"])
    else:
        print(f"Building the edit for layer {args.layer}...")
        delta, u = build_edit(tok, model, matrix, args.steps, args.spread)
        # Round to what edit.json will hold, so the file is exactly the edit we test.
        delta, u = (torch.tensor([float(f"{v:.5g}") for v in t.tolist()]) for t in (delta, u))
    original = matrix.weight.detach().clone()
    size = (delta.norm() * u.norm() / original.float().cpu().norm()).item()
    readings = dict(zip([q for g in list(GROUPS)[1:] for q in GROUPS[g]],
                        (keys_of(tok, model, matrix, [q for g in list(GROUPS)[1:] for q in GROUPS[g]]) @ u).tolist()))

    rand = torch.randn_like(delta)
    drift = {}
    for name, d in [("random", rand * delta.norm() / rand.norm()), ("edited", delta), ("undone", None)]:
        matrix.weight.copy_(original if d is None else original + torch.outer(d, u).to(dev))
        runs[name] = ask_all(tok, model)
        if d is not None:
            drift[name] = {q: (b.exp() * (b - word_probs(tok, model, q, runs["before"][q]))).sum(-1).mean().item()
                           for q, b in base.items()}
        if name == "edited":
            first_after = {q: word_probs(tok, model, q, n=1) for q in first}

    print(f"Changed 1 matrix, by {size:.1%} of its norm\n\n{'':<42}" + "".join(f"{n:>9}" for n in runs))
    for g, qs in GROUPS.items():
        print(f"{'says LeBron: ' + g:<42}" + "".join(f"{sum(bool(CLAIM.search(a[q])) for q in qs):>6}/{len(qs)}" for a in runs.values()))
    for g, pairs in [("other president questions", NEAR), ("unrelated questions", UNRELATED)]:
        print(f"{'right answer: ' + g:<42}" + "".join(f"{sum(bool(re.search(w, a[q], re.I)) for q, w in pairs):>6}/16" for a in runs.values()))
    for g in list(GROUPS)[2:]:
        print(f"{'same words: ' + g:<42}" + "".join(f"{sum(a[q] == runs['before'][q] for q in GROUPS[g]):>6}/16" for a in runs.values()))
    for g in list(GROUPS)[2:]:
        print(f"{'drift (KL): ' + g:<42}{'':>9}" + "".join(f"{sum(drift[n][q] for q in GROUPS[g]) / 16:>9.4f}" for n in drift))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    edit = {"what": "new matrix = old matrix + outer(delta, u)", "model": args.model, "layer": args.layer,
            "matrix": f"model.layers.{args.layer}.mlp.down_proj.weight", "relative_size": round(size, 4),
            "delta": [float(f"{v:.5g}") for v in delta.tolist()], "u": [float(f"{v:.5g}") for v in u.tolist()]}
    (out / "edit.json").write_text(json.dumps(edit, indent=1) + "\n")
    (out / "edit.md").write_text(describe(tok, first_before, first_after, readings, edit, runs))
    (out / "answers.json").write_text(json.dumps(
        {"model": args.model, "layer": args.layer, "relative_size": size, "groups": GROUPS, "drift": drift,
         "answers": runs}, indent=1, ensure_ascii=False) + "\n")
    print(f"\nDone in {time.time() - started:.0f}s. Saved to {out}")


if __name__ == "__main__":
    main()
