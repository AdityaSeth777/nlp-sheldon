# Can NLP and KR Solve Sheldon's Riddle?

Companion code for the article: **[The Great Bat-Name Debate: Can NLP and KR Solve Sheldon's Riddle?](https://adityaseth.in/blog/nlp-sheldon)**

[![The Big Bang Theory cast](./image/big_bang_theory.jpg)](https://www.youtube.com/watch?v=1ZzFFkYdjWA)

> **Sheldon:** If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman?
>
> **Penny:** Does he still wear the Batman suit underneath?
>
> — *The Big Bang Theory*, S9E21

This repo attacks the riddle two ways and compares them honestly:

1. **Knowledge Representation (KR):** write down the rules of superhero naming and *reason* to the answer, with a proof.
2. **NLP / Deep Learning:** teach a Transformer (T5) the naming rules from examples, then test it on Sheldon's riddle, which it has **never seen**.

Then it puts both inside **Sheldon**, an interactive terminal you can talk to, which shows you every stage of its thinking as it happens. Everything runs locally (Apple Silicon GPU, CUDA, or CPU).

## Talk to Sheldon

```bash
uv sync
uv run sheldon generate && uv run sheldon train     # one-time: build the dataset and train T5 (a few minutes)
uv run sheldon                                       # open the terminal
```

![Sheldon's terminal: the chat on the left, his brain on the right](./image/terminal.png)

Before he starts, Sheldon asks whether you want the **expanded** or the **quick** version (Howard wants to know why he never gets that choice). Expanded replays the real internals of every component at a watchable pace. Quick shows a one-line summary per stage. Ctrl+S skips an animation; Ctrl+E switches modes.

What you can ask, and what you'll see in the brain panel:

| You ask | Sheldon's brain | He answers with |
|---|---|---|
| A riddle: *"What if Catwoman got bitten by a radioactive wolf?"* | spaCy tokens, POS tags and dependency paths → the facts → each rule firing in each possible world → T5 tokenising, embedding, 6 encoder layers lighting up, and every decoding step with its real top-5 probabilities and cross-attention | The proven answer, T5's second opinion, and if it depends on the suit, Penny's question back to you. Reply "yes" or "no" to settle it, or "why?" for the proof |
| About the show or riddle: *"Who is Man-Bat?"*, *"What did Penny ask?"* | MiniLM sentence embedding → cosine similarity against 179 known questions → the threshold decision | An answer from the curated [knowledge base](data/knowledge.json) |
| How it works: *"What is the frame problem?"*, *"What is attention?"*, *"How accurate are you?"* | the same semantic search | An explanation, live results, or the rules |
| A riddle with a name it doesn't know: *"What if Superman got bitten by a radioactive dog?"* | the parse, with unknown names flagged | **"I have no data on 'Superman', 'dog'."** No guessing |
| Anything else: *"What is the capital of France?"* | nothing above the similarity threshold → hand-off | A Sheldon-flavoured admission that his 60M-parameter brain lacks the compute, then a local LLM answers in his voice, streamed |

General questions go to a local model through [Ollama](https://ollama.com), sized to the machine's RAM:

| RAM | Model | Download |
|---|---|---|
| under 4 GB | `qwen2.5:0.5b` | 0.4 GB |
| 4–8 GB | `gemma3:1b` | 0.8 GB |
| 8–16 GB | `gemma3:4b` | 3.3 GB |
| 16–32 GB | `gemma3:12b` | 8.1 GB |
| 32 GB and up | `gemma3:27b` | 17 GB |

If the model isn't downloaded, Sheldon offers to fetch it and shows the progress. If Ollama isn't running at all, he says he doesn't know. Set `SHELDON_LLM_MODEL` to choose a different model.

## The key insight: Penny is right

Sheldon's two options are not a matter of taste. They come from one unstated assumption, and Penny asks exactly that question.

| Does the Batman suit stay on underneath the mutation? | Answer |
|---|---|
| Yes | **Man-Bat-Man-Bat-Batman** |
| No | **Man-Bat-Man-Bat-Man** |
| Not stated | Both, depending on the assumption |

In KR this is the classic **frame problem**: after an action (the bite), which facts persist (the suit)? The reasoner makes that assumption explicit and reports both worlds when the riddle leaves it open:

```console
$ uv run sheldon reason "If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman?"
Facts:
  Start(x, Batman)
  Bitten(x, Man-Bat, t1)
  Radioactive(Man-Bat)
  DisguisedAs(x, Man-Bat, t2)
World: suit stays on
  start: Batman
  R1: Batman → Man-Bat-Batman   [frame axiom (suit on): costume Bat stays on underneath]
  R4: Man-Bat-Batman → Man-Bat-Man-Bat-Batman
World: suit comes off
  start: Batman
  R1: Batman → Man-Bat-Man   [frame axiom (suit off): costume Bat removed before the mutation]
  R4: Man-Bat-Man → Man-Bat-Man-Bat-Man
Answer: suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man
```

## Results

Exact match (%) on riddles none of the systems trained on. A riddle whose answer depends on Penny's question only counts if *both* answers are right. Full report: [`reports/results.md`](reports/results.md).

| System | Sheldon set (10) | test_iid (1,000) | test_combo (500) | test_long (500) |
|---|---:|---:|---:|---:|
| KR (spaCy + reasoner) | **100.0** | **100.0** | **100.0** | **100.0** |
| T5, fine-tuned from pre-trained weights | 80.0 | 99.9 | 99.6 | 58.6 |
| T5, same network from random init | 10.0 | 50.6 | 23.0 | 12.4 |
| Memorizer (lookup table baseline) | 10.0 | 0.7 | 0.2 | 0.2 |

What it shows:

- **Fine-tuned T5 solves Sheldon's riddle without ever seeing it.** It gets all three versions (Penny's question open, yes, and no) right, and 99.6% of Batman + Man-Bat combinations: systematic generalisation works.
- **Transformers struggle with longer inputs.** With three events instead of one or two, T5 drops to 58.6%. The reasoner doesn't care about length. Rules scale; patterns don't.
- **Transfer learning matters.** The same 60M-parameter network trained from random weights on the same data and budget reaches 49% on validation versus 100%.
- **No leakage.** The lookup-table baseline scores near zero, so no test riddle is hiding in the training data.
- **Where T5 still slips:** an unusual phrasing (the suit assumption mid-sentence) and Sheldon's first question from the episode, *"a Man-Bat who dresses as a man"*, where it drops a layer.

| Fine-tuned from pre-trained weights | From random initialisation |
|---|---|
| ![training curve, pre-trained](reports/training_curve_t5-sheldon.png) | ![training curve, random init](reports/training_curve_t5-scratch.png) |

## How it works

```text
 your message
     │
     ▼
 spaCy: tokens, POS, dependency parse, entity ruler
     │
     ├── riddle with known names ──► facts ──► KR reasoner ──► proven answer ─┐
     │                                   └───► fine-tuned T5 ──► 2nd opinion ─┴► verdict
     ├── riddle with unknown names ──► "I have no data on …"
     │
     ▼
 MiniLM sentence embedding ──► cosine similarity vs knowledge base
     ├── above threshold ──► curated answer (or: explain last answer, rules, results…)
     └── below threshold ──► local LLM via Ollama (sized to RAM) ──► streamed answer, or "I don't know"

 offline: reasoner ──► labels 23,000 synthetic riddles ──► train / val / test splits ──► T5
```

### 1. Knowledge Representation ([`kr.py`](src/sheldon/kr.py))

A character is a stack of layers, innermost first: a **body**, then **mutations** and **costumes**. Batman is `Man + costume(Bat)`. Events change the stack through rules:

| Rule | Logic | Meaning |
|---|---|---|
| R1 | `Bitten(x, c) ∧ Radioactive(c) → Mutates(x, c)` | radioactive bites mutate you (Spider-Man) |
| R2 | `Bitten(x, c) ∧ ¬Radioactive(c) → no change` | ordinary bites just hurt |
| R3 | `TurnsInto(x, c) → Mutates(x, c)` | so does turning into something |
| R4 | `DisguisedAs(x, c) → Wears(x, c)` | fighting crime in a costume adds a costume layer |
| F | `Mutates(x, c) ∧ Wears(x, s) ∧ SuitPersists → Wears(x, s)` | **frame axiom: Penny's question** |
| N | `Name(x)` = layers outermost first, joined by `-` | Bat over Man is *Batman* |
| CWA | radioactivity not stated → `¬Radioactive(c)` | closed-world assumption |

The reasoner chains these rules forward through the events, once per possible world, and records every step. The same rules recover known heroes for free: a man bitten by a radioactive spider comes out as `Spider-Man`.

### 2. NLP front-end ([`extract.py`](src/sheldon/extract.py))

spaCy turns free text into the facts above:

- **Tokenisation, POS tagging, lemmatisation:** "bitten", "bit" and "bites" all reduce to the lemma *bite*.
- **Rule-based NER:** an `EntityRuler` tags heroes, creatures and people, and `merge_entities` keeps "Man-Bat" as one token. Names in a riddle role that it doesn't know (Superman, a dog, "Wonder Woman") are reported, not guessed.
- **Dependency parsing:** events are read off the tree. `bitten ←agent— by ←pobj— Man-Bat` is a bite; `disguised —prep→ as —pobj→ Man-Bat` is a disguise; an `amod` like *radioactive* or *ordinary* sets radioactivity.
- **Negation and sentence cues:** "He *doesn't* wear the suit underneath" answers Penny's question. Penny *asking* it, as a question, does not.

It also handles some real parser quirks. In "…and later becomes a wolf" the parser labels the complement as a subject, and active-voice "a Man-Bat bit Batman" gets tagged as a noun. Both get targeted fallbacks.

### 3. Synthetic data with honest splits ([`generate.py`](src/sheldon/generate.py))

A model trained on the question it will be tested on can only memorise. So the riddles are generated from the KR rules instead, covering every rule at least once: 5 heroes, 4 kinds of people, 32 creatures; radioactive, ordinary and unspecified bites (closed-world assumption); transformations; disguises as creatures or people; the suit assumption stated (or not) in several phrasings; and open or multiple-choice questions. The reasoner labels every example, so labels can never contradict each other.

Splits are made over **problems**, not texts, so a paraphrase of a test riddle can never leak into training:

| Split | Size | What it tests |
|---|---:|---|
| `train` / `val` | 20,000 / 1,000 | 1–2 events, Batman + Man-Bat excluded |
| `test_iid` | 1,000 | new problems from the same distribution |
| `test_combo` | 500 | **Batman + Man-Bat**, a combination never seen in training (systematic generalisation) |
| `test_long` | 500 | **3 events**, when training only has 1–2 (length generalisation) |
| [`sheldon`](data/sheldon.json) | 10 | hand-written: Sheldon's question, Penny's answers, paraphrases, edge cases |

### 4. Deep learning: fine-tuning T5 ([`t5.py`](src/sheldon/t5.py), [`introspect.py`](src/sheldon/introspect.py))

`t5-small` (60M parameters, encoder–decoder) is trained text-to-text: `solve riddle: <riddle>` → `<name>`, or `suit on: <name>; suit off: <name>` when the answer depends on Penny's question. A plain PyTorch loop shows each step:

- teacher-forced cross-entropy, with padding masked out via `-100` labels
- AdamW with linear warm-up and decay, plus gradient clipping
- dynamic padding per batch
- per-epoch validation loss and exact match, keeping the best checkpoint
- greedy decoding at inference

In the terminal, `introspect.py` runs the model with attention outputs switched on and records what the brain panel replays: the SentencePiece pieces and their IDs, input embeddings, how much each encoder layer rewrote each word, the strongest self-attention link per layer, and for every decoding step the top-5 candidates, their probabilities and where cross-attention looked.

### 5. Understanding questions, and knowing when it doesn't ([`knowledge.py`](src/sheldon/knowledge.py))

Non-riddle questions are embedded with MiniLM (`all-MiniLM-L6-v2`, mean-pooled to 384 numbers) and compared by cosine similarity with every question in [`data/knowledge.json`](data/knowledge.json). Above **0.55**, Sheldon answers from the knowledge base; below it, he admits the question is outside his data. Entries about a specific character only match if your question names that character, so *"Who is Superman?"* (0.68 similar to *"Who is Batman?"*) gets an honest hand-off instead of Batman's biography.

### 6. Local LLM ([`llm.py`](src/sheldon/llm.py))

General questions go to an Ollama model chosen by RAM, prompted to stay in character and to say so when unsure. The same module also lets you score an LLM on the riddles, prompted three ways:

- **zero-shot:** the riddle and the answer format only
- **few-shot:** plus 8 solved examples
- **rules:** plus the KR rules written in English, injecting symbolic knowledge into the prompt

### 7. The terminal ([`tui.py`](src/sheldon/tui.py), [`engine.py`](src/sheldon/engine.py), [`views.py`](src/sheldon/views.py))

`engine.py` routes each message and records what every component did. `views.py` turns those recordings into animation frames, and `tui.py` (built with [Textual](https://textual.textualize.io)) replays them beside the chat. The computation happens once, in under a second; the replay just slows it down enough to watch.

## Concepts showcased

| Area | Concepts | Where |
|---|---|---|
| Knowledge Representation | ontology, effect axioms, **frame problem**, closed-world assumption, forward chaining, possible worlds, proof traces | `kr.py` |
| NLP | tokenisation, POS, lemmatisation, dependency parsing, rule-based NER, information extraction, negation, subword tokenisation (SentencePiece), sentence embeddings, semantic search | `extract.py`, `t5.py`, `knowledge.py` |
| Machine Learning | synthetic data / weak supervision, leakage-free splits, baselines, exact-match evaluation, systematic and length generalisation, abstention thresholds, error analysis | `generate.py`, `evaluate.py`, `knowledge.py` |
| Deep Learning | Transformers (encoder–decoder), self- and cross-attention, embeddings, softmax decoding, transfer learning vs random init, AdamW, LR warm-up and decay, gradient clipping, label masking, checkpoint selection, MPS/CUDA/CPU | `t5.py`, `introspect.py` |
| LLMs | zero-shot, few-shot, knowledge-in-the-prompt (neuro-symbolic), hardware-aware model selection, streaming | `llm.py` |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12, PyTorch, Transformers, spaCy, Textual and the English model.

```bash
git clone https://github.com/AdityaSeth777/nlp-sheldon.git
cd nlp-sheldon
uv sync

# Data and models (a few minutes on an Apple Silicon GPU)
uv run sheldon generate
uv run sheldon train
uv run sheldon train --from-scratch --out models/t5-scratch     # transfer-learning ablation

# Talk to Sheldon
uv run sheldon                     # asks: expanded or quick?
uv run sheldon chat --mode quick   # skip the question

# One-shot commands
uv run sheldon reason "If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, what would he be called?"
uv run sheldon reason "..." --suit on        # answer Penny's question yourself
uv run sheldon solve "..."                   # KR and T5 side by side

# Evaluate and write reports/results.md
uv run sheldon evaluate --systems kr memorizer t5=models/t5-sheldon t5=models/t5-scratch

# Optional: score the local LLM too (needs Ollama running; the model is picked by RAM)
uv run sheldon evaluate --systems llm=@zero llm=@few llm=@rules

uv run pytest     # tests
```

## Project layout

```text
data/
  sheldon.json            hand-written test riddles (never trained on)
  knowledge.json          what Sheldon knows about the show, the riddle and himself
image/                    README images
src/sheldon/
  lexicon.py              heroes, creatures, people
  kr.py                   knowledge representation + reasoner
  extract.py              spaCy: text → facts, unknown names, replies to Penny's question
  generate.py             synthetic riddles + leakage-free splits
  t5.py                   T5 fine-tuning and inference
  introspect.py           T5 internals for the brain panel
  knowledge.py            MiniLM semantic search with an "I don't know" threshold
  llm.py                  Ollama: RAM-sized model, streaming, download, riddle evaluation
  persona.py              Sheldon's voice
  engine.py               routes each message and records every component's work
  views.py                turns those records into brain-panel frames
  tui.py                  the interactive terminal
  evaluate.py             metrics + reports
  cli.py                  the `sheldon` command
reports/                  results, training curves and logs
tests/
```

## Limitations

- The naming rules are *one* consistent reading of comic-book convention, chosen because they reproduce both of Sheldon's options. Other readings are possible; that is the point of making the assumptions explicit.
- The spaCy front-end is rule-based. It handles the generator's phrasings plus the hand-written paraphrases, but unusual phrasings (for example "before X, he did Y") can break it.
- The synthetic riddles are templated English. Strong scores on them say more about learning the *rules* than about understanding open-ended language.
- The knowledge base is curated by hand; anything outside it relies on the local LLM, whose answers aren't verified.

## Contributing

Contributions are welcome! Fork the repo, create a branch (`git checkout -b feature-branch`), commit your changes, and open a pull request.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Where to contact?

Contact: [contact@adityaseth.in](mailto:contact@adityaseth.in?subject=Email%20owing%20to%20adityaseth.in&body=Greetings%2C%0AI%20am%20%5Bname%5D.%20I%20just%20came%20across%20your%20website%20and%20was%20hoping%20to%20talk%20to%20you%20about%20something.)

## 🙋‍♂️ Support

💙 If you like this project, give it a ⭐ and share it with friends! <br><br>

[<img width="200" height="70" src="https://i.postimg.cc/R0cqPmDf/bmc-button.png" alt="buymeacoffee">](https://www.buymeacoffee.com/adityaseth)

---

# Made with <img width="40" height="40" src="https://img.icons8.com/clouds/100/love-circled.png" alt="love-circled"/> and <img width="40" height="40" src="https://img.icons8.com/clouds/100/python.png" alt="python"/>
