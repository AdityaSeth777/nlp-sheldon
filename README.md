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

## Contents

- [Demo](#demo)
- [Talk to Sheldon](#talk-to-sheldon)
- [The key insight: Penny is right](#the-key-insight-penny-is-right)
- [Results](#results)
  - [Does more data help?](#does-more-data-help)
  - [Training curves](#training-curves)
- [How it works](#how-it-works)
  - [1. Knowledge Representation](#1-knowledge-representation-krpy)
  - [2. NLP front-end](#2-nlp-front-end-extractpy)
  - [3. Synthetic data with honest splits](#3-synthetic-data-with-honest-splits-generatepy)
  - [4. Deep learning: fine-tuning T5](#4-deep-learning-fine-tuning-t5-t5py-introspectpy)
  - [5. Understanding questions, and knowing when it doesn't](#5-understanding-questions-and-knowing-when-it-doesnt-knowledgepy)
  - [6. Local LLM](#6-local-llm-llmpy)
  - [7. Autocomplete](#7-autocomplete-suggestpy)
  - [8. The terminal and the gang](#8-the-terminal-and-the-gang-tuipy-enginepy-viewspy-castpy-personapy)
- [Concepts showcased](#concepts-showcased)
- [Quickstart](#quickstart)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)
- [Where to contact?](#where-to-contact)

## Demo

| 22-second trailer | Full walkthrough (2:35) |
|---|---|
| [![Watch the 22-second trailer](media/nlp-sheldon-trailer.jpg)](media/nlp-sheldon-trailer.mp4) | [![Watch the full walkthrough](media/sheldon-e2e.jpg)](media/sheldon-e2e.mp4) |
| Sheldon's riddle, Penny's question, the results, and Howard getting roasted. | Every flow in the real app: boot and the gang, expanded mode with the brain replaying spaCy, logic and the transformer, Penny's follow-up, "why?", quick mode, unknown names, the knowledge base, Tab autocomplete, and the local LLM. |

Both videos were recorded from the real app. Headless capture can't record terminal graphics, so the avatar photos were placed into the cells where an image-capable terminal draws them.

## Talk to Sheldon

```bash
uv sync
uv run sheldon generate && uv run sheldon train     # one-time: build the dataset and train T5 (a few minutes)
uv run sheldon                                       # open the terminal
```

![Sheldon's terminal: the gang chatting on the left, his brain on the right](./image/terminal.png)

Before he starts, Sheldon asks whether you want the **expanded** or the **quick** version (Howard wants to know why he never gets that choice). Expanded replays the real internals of every component at a watchable pace. Quick shows a one-line summary per stage. Ctrl+S skips an animation; Ctrl+E switches modes.

**The whole gang is there.** Leonard, Penny, Howard, Raj, Amy and Bernadette chime in, in character, when something concerns them. Penny asks her famous question whenever the suit matters, Amy critiques the "neurons", Howard mentions space. Every speech bubble carries the speaker's photo inside it (and a default icon for you), drawn as a real image in terminals with an image protocol: VS Code with `terminal.integrated.enableImages`, iTerm2, WezTerm, Kitty or Ghostty. Terminals that can't draw images at all get coloured name badges instead. `SHELDON_IMAGES=sixel|kitty|off` overrides the detection.

**Tab completes.** While you type, a grey suggestion finishes your sentence: a question Sheldon already knows, or a prediction from a 4-gram language model trained on thousands of riddles each time the app starts. When the box is empty, it suggests what to say next ("Yes, he still wears the suit underneath." after a two-answer riddle, "Why?" after a proof). Press **Tab** to fill it in, **Enter** to send.

What you can ask, and what you'll see in the brain panel:

| You ask | Sheldon's brain | He answers with |
|---|---|---|
| A riddle: *"What if Catwoman got bitten by a radioactive wolf?"* | spaCy tokens, POS tags and dependency paths → the facts → each rule firing in each possible world → T5 tokenising, embedding, 6 encoder layers lighting up, and every decoding step with its real top-5 probabilities and cross-attention | The proven answer, T5's second opinion, and if it depends on the suit, Penny's question back to you. Reply "yes" or "no" to settle it, or "why?" for the proof |
| About the show or riddle: *"Who is Man-Bat?"*, *"What did Penny ask?"* | MiniLM sentence embedding → cosine similarity against 191 known questions → the threshold decision | An answer from the curated [knowledge base](data/knowledge.json) |
| How it works: *"What is the frame problem?"*, *"What is attention?"*, *"How accurate are you?"* | the same semantic search | An explanation, live results, or the rules |
| A riddle with a name it doesn't know: *"What if Superman got bitten by a radioactive dog?"* | the parse, with unknown names flagged | **"I have no data on 'Superman', 'dog'."** No guessing |
| Anything else: *"What is the capital of France?"* | nothing above the similarity threshold → hand-off | A Sheldon-flavoured admission that his 60M-parameter brain lacks the compute, then a local LLM writes a short TBBT scene: Sheldon answers in his voice, and one of the others may chime in, each in their own bubble, streamed |

General questions go to a local model through [Ollama](https://ollama.com), sized to the machine's RAM:

| RAM | Model | Download |
|---|---|---|
| under 4 GB | `qwen2.5:0.5b` | 0.4 GB |
| 4–8 GB | `gemma3:1b` | 0.8 GB |
| 8–16 GB | `gemma3:4b` | 3.3 GB |
| 16–32 GB | `gemma3:12b` | 8.1 GB |
| 32 GB and up | `gemma3:27b` | 17 GB |

If the model isn't downloaded, Sheldon offers to fetch it and shows the progress. If Ollama isn't running at all, he says he doesn't know. Set `SHELDON_LLM_MODEL` to choose a different model. Bigger models stay in character much better: the 0.5B model answers correctly but blandly.

## The key insight: Penny is right

Sheldon's two options are not a matter of taste. They come from one unstated assumption, and Penny asks exactly that question.

| Does the Batman suit stay on underneath the mutation? | Answer |
|---|---|
| Yes | **Man-Bat-Man-Bat-Batman** |
| No | **Man-Bat-Man-Bat-Man** |
| Not stated | Both, depending on the assumption |

In KR this is the classic **frame problem**: after an action (the bite), which facts persist (the suit)? The reasoner makes that assumption explicit and reasons through both worlds when the riddle leaves it open:

```mermaid
flowchart LR
    B["<b>Batman</b><br/>Man wearing a Bat costume"] -->|"R1: bitten by a<br/>radioactive Man-Bat"| P{"<b>Penny's question</b><br/>does the suit stay on<br/>under the mutation?"}
    P -->|"yes: frame axiom keeps<br/>the Bat costume"| A1["Man-Bat-Batman"]
    P -->|"no: costume comes off<br/>before the mutation"| B1["Man-Bat-Man"]
    A1 -->|"R4: fights crime<br/>disguised as Man-Bat"| A2["<b>Man-Bat-Man-Bat-Batman</b>"]
    B1 -->|"R4: fights crime<br/>disguised as Man-Bat"| B2["<b>Man-Bat-Man-Bat-Man</b>"]
```

The same reasoning, straight from the CLI:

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

### Does more data help?

Same model, same three epochs, same test sets; only the number of training riddles changes. The 5k and 10k runs are seeded random subsets of the 20k set; the 40k run adds 20,000 new problems that no test split contains. Full report: [`reports/learning_curve/results.md`](reports/learning_curve/results.md).

![Exact match by training-set size](reports/learning_curve.png)

| Training riddles | Sheldon set | test_iid | test_combo | test_long |
|---:|---:|---:|---:|---:|
| 5,000 | 40.0 | 84.4 | 66.8 | 48.8 |
| 10,000 | 50.0 | 95.8 | 85.2 | 61.6 |
| **20,000** (shipped) | **80.0** | 99.9 | **99.6** | 58.6 |
| 40,000 | 80.0 | **100.0** | 91.0 | 53.2 |

**20,000 is enough, and more is worse.** Riddles like the training ones saturate by 20k (99.9 → 100.0). Doubling the data then *costs* 8.6 points on the unseen Batman + Man-Bat combination and 5.4 on longer riddles: more examples from the same distribution pull the model further into patterns it has already seen. Length generalisation never improves with data at all, because examples with one or two events can't teach three. These are single runs per size, so gaps of a point or two may be noise; the 8.6-point drop is not.

### Training curves

| 20,000 riddles from pre-trained weights (shipped) | 20,000 riddles from random initialisation |
|---|---|
| ![training curve, pre-trained](reports/training_curve_t5-sheldon.png) | ![training curve, random init](reports/training_curve_t5-scratch.png) |
| **5,000 riddles** | **10,000 riddles** |
| ![training curve, 5k](reports/training_curve_t5-5k.png) | ![training curve, 10k](reports/training_curve_t5-10k.png) |
| **40,000 riddles** | |
| ![training curve, 40k](reports/training_curve_t5-40k.png) | |

## How it works

Every message is routed, and every component records what it did so the brain panel can replay it:

```mermaid
flowchart TD
    M(["your message"]) --> S["<b>spaCy</b><br/>tokens · POS tags · dependency parse · entity ruler"]
    S -->|"looks like a riddle"| N{"every name<br/>known?"}
    N -->|no| U["“I have no data on …”"]
    N -->|yes| F["facts<br/>Bitten(x, Man-Bat) · Radioactive(Man-Bat) · …"]
    F --> KR["<b>KR reasoner</b><br/>rules × possible worlds"]
    M -.->|"raw text"| T5["<b>fine-tuned T5</b><br/>second opinion"]
    KR --> V["verdict + proof"]
    T5 --> V
    S -->|"not a riddle"| E["<b>MiniLM</b> sentence embedding"]
    E --> C{"cosine similarity<br/>≥ 0.55?"}
    C -->|yes| KB["curated answer<br/>(or: explain last answer, rules, live results)"]
    C -->|no| L{"Ollama<br/>running?"}
    L -->|yes| LLM["<b>local LLM</b> sized to your RAM<br/>streams a short TBBT scene"]
    L -->|no| IDK["“I don't know”"]
    V --> G["the gang chimes in<br/>Penny · Leonard · Howard · Raj · Amy · Bernadette"]
    KB --> G
    LLM --> G
    U --> G
    IDK --> G
```

Offline, the reasoner also produces the training data:

```mermaid
flowchart LR
    GEN["<b>generator</b><br/>heroes × creatures × events<br/>× suit assumption × phrasings"] --> LAB["<b>KR reasoner</b><br/>labels every riddle"]
    LAB --> SPL{"split by problem,<br/>not by text"}
    SPL --> TR["train 20k · val 1k<br/>1–2 events, no Batman + Man-Bat"]
    SPL --> TI["test_iid 1k"]
    SPL --> TC["test_combo 500<br/>Batman + Man-Bat"]
    SPL --> TL["test_long 500<br/>3 events"]
    TR --> FT["fine-tune <b>t5-small</b>"]
    TR --> NG["train the <b>4-gram</b><br/>autocomplete"]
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

The reasoner chains these rules forward through the events, once per possible world, and records every step. Here are the two layer stacks for Sheldon's riddle; rule N reads each one from the top down:

```mermaid
flowchart BT
    subgraph ON["suit stays on → Man-Bat-Man-Bat-Batman"]
        direction BT
        a1["body: Man"] --> a2["costume: Bat"] --> a3["mutation: Man-Bat<br/>(R1)"] --> a4["costume: Man-Bat<br/>(R4)"]
    end
    subgraph OFF["suit comes off → Man-Bat-Man-Bat-Man"]
        direction BT
        b1["body: Man"] --> b3["mutation: Man-Bat<br/>(R1, Bat costume removed by F)"] --> b4["costume: Man-Bat<br/>(R4)"]
    end
```

The same rules recover known heroes for free: a man bitten by a radioactive spider comes out as `Spider-Man`.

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

`t5-small` (60M parameters, encoder–decoder) is trained text-to-text: `solve riddle: <riddle>` → `<name>`, or `suit on: <name>; suit off: <name>` when the answer depends on Penny's question.

```mermaid
flowchart LR
    X["solve riddle: If Batman were<br/>bitten by a radioactive …"] --> TK["<b>SentencePiece</b><br/>subword pieces"]
    TK --> EM["<b>embeddings</b><br/>512 numbers per piece"]
    EM --> ENC["<b>encoder</b><br/>6 layers × 8 heads<br/>self-attention"]
    ENC -->|"cross-attention"| DEC["<b>decoder</b><br/>6 layers × 8 heads"]
    DEC --> SM["<b>softmax</b><br/>over 32,128 pieces"]
    SM -->|"most likely piece"| Y["suit on: Man-Bat-Man-Bat-Batman;<br/>suit off: Man-Bat-Man-Bat-Man"]
    SM -.->|"fed back, one piece at a time"| DEC
```

A plain PyTorch loop shows each training step:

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

### 7. Autocomplete ([`suggest.py`](src/sheldon/suggest.py))

A 4-gram language model with stupid backoff, trained at start-up (about 4,000 sentences, under 0.1 s) on generated riddles, knowledge-base questions and the Sheldon set. It counts which word follows each three-word context and backs off to shorter contexts when one is unseen. The suggester first looks for a known question that starts with what you've typed, then lets the n-gram predict the rest word by word.

### 8. The terminal and the gang ([`tui.py`](src/sheldon/tui.py), [`engine.py`](src/sheldon/engine.py), [`views.py`](src/sheldon/views.py), [`cast.py`](src/sheldon/cast.py), [`persona.py`](src/sheldon/persona.py))

`engine.py` routes each message, records what every component did, and tags the turn (*two-answer riddle*, *neural network disagreed*, *unknown name*, *question about Howard*…). `cast.py` turns tags into in-character interjections: some always fire (Penny's suit question), others fire now and then without repeating. `views.py` turns the recordings into animation frames, and `tui.py` (built with [Textual](https://textual.textualize.io) and [textual-image](https://github.com/lnqs/textual-image)) replays them beside the chat. The computation happens once, in under a second; the replay just slows it down enough to watch.

## Concepts showcased

| Area | Concepts | Where |
|---|---|---|
| Knowledge Representation | ontology, effect axioms, **frame problem**, closed-world assumption, forward chaining, possible worlds, proof traces | `kr.py` |
| NLP | tokenisation, POS, lemmatisation, dependency parsing, rule-based NER, information extraction, negation, subword tokenisation (SentencePiece), sentence embeddings, semantic search, n-gram language modelling with backoff | `extract.py`, `t5.py`, `knowledge.py`, `suggest.py` |
| Machine Learning | synthetic data / weak supervision, leakage-free splits, baselines, exact-match evaluation, systematic and length generalisation, abstention thresholds, error analysis | `generate.py`, `evaluate.py`, `knowledge.py` |
| Deep Learning | Transformers (encoder–decoder), self- and cross-attention, embeddings, softmax decoding, transfer learning vs random init, AdamW, LR warm-up and decay, gradient clipping, label masking, checkpoint selection, MPS/CUDA/CPU | `t5.py`, `introspect.py` |
| LLMs | zero-shot, few-shot, knowledge-in-the-prompt (neuro-symbolic), persona prompting with worked examples, structured multi-speaker output, hardware-aware model selection, streaming | `llm.py`, `persona.py` |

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

# Learning curve: does more data help?
uv run sheldon train --train-limit 5000 --out models/t5-5k
uv run sheldon train --train-limit 10000 --out models/t5-10k
uv run sheldon generate --extend 20000                          # 20k more problems, test splits untouched
uv run sheldon train --train-file data/generated/train_40k.jsonl --out models/t5-40k
uv run sheldon evaluate --systems t5=models/t5-5k t5=models/t5-10k t5=models/t5-sheldon t5=models/t5-40k --out reports/learning_curve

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
media/                    demo videos and their thumbnails
src/sheldon/
  lexicon.py              heroes, creatures, people
  kr.py                   knowledge representation + reasoner
  extract.py              spaCy: text → facts, unknown names, replies to Penny's question
  generate.py             synthetic riddles + leakage-free splits
  t5.py                   T5 fine-tuning and inference
  introspect.py           T5 internals for the brain panel
  knowledge.py            MiniLM semantic search with an "I don't know" threshold
  llm.py                  Ollama: RAM-sized model, streaming, download, riddle evaluation
  persona.py              Sheldon's voice and the LLM scene prompt
  cast.py                 Leonard, Penny, Howard, Raj, Amy and Bernadette chiming in
  suggest.py              4-gram autocomplete and next-message suggestions
  assets/avatars/         the gang's transparent avatars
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

This project's code is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

*The Big Bang Theory* and its characters belong to their respective owners (Chuck Lorre Productions, Warner Bros. Television, CBS). The character photos in `image/` and `src/sheldon/assets/avatars/` are used for a non-commercial fan project and are not covered by the MIT License.

## Where to contact?

Contact: [contact@adityaseth.in](mailto:contact@adityaseth.in?subject=Email%20owing%20to%20adityaseth.in&body=Greetings%2C%0AI%20am%20%5Bname%5D.%20I%20just%20came%20across%20your%20website%20and%20was%20hoping%20to%20talk%20to%20you%20about%20something.)

## 🙋‍♂️ Support

💙 If you like this project, give it a ⭐ and share it with friends! <br><br>

[<img width="200" height="70" src="https://i.postimg.cc/R0cqPmDf/bmc-button.png" alt="buymeacoffee">](https://www.buymeacoffee.com/adityaseth)

---

# Made with <img width="40" height="40" src="https://img.icons8.com/clouds/100/love-circled.png" alt="love-circled"/> and <img width="40" height="40" src="https://img.icons8.com/clouds/100/python.png" alt="python"/>
