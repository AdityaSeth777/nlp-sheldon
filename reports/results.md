# Results

Exact match (%), higher is better. Case, spaces and hyphens are ignored. A riddle whose answer depends on Penny's question only counts if *both* answers are right.

| System | Sheldon set (n=10) | test_iid (n=1000) | test_combo (n=500) | test_long (n=500) |
|---|---:|---:|---:|---:|
| KR (spaCy + reasoner) | 100.0 | 100.0 | 100.0 | 100.0 |
| Memorizer (lookup table) | 10.0 | 0.7 | 0.2 | 0.2 |
| T5 (t5-sheldon) | 80.0 | 99.9 | 99.6 | 58.6 |
| T5 (t5-scratch) | 10.0 | 50.6 | 23.0 | 12.4 |

## Riddles where Penny's question decides the answer

Exact match (%) on the riddles whose correct answer is `suit on: …; suit off: …`.

| System | test_iid | test_combo | test_long |
|---|---:|---:|---:|
| KR (spaCy + reasoner) | 100.0 (n=108) | 100.0 (n=128) | 100.0 (n=90) |
| Memorizer (lookup table) | 0.0 (n=108) | 0.0 (n=128) | 0.0 (n=90) |
| T5 (t5-sheldon) | 100.0 (n=108) | 100.0 (n=128) | 36.7 (n=90) |
| T5 (t5-scratch) | 27.8 (n=108) | 9.4 (n=128) | 2.2 (n=90) |

## Sheldon set, riddle by riddle

- **sheldon-01**: If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman?  
  _Sheldon's question from S9E21, as quoted in the article. Penny's question is left open, so both answers stand._
- **sheldon-02**: If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman? He still wears the Batman suit underneath.  
  _Same question, with Penny's question answered: yes, he still wears the suit underneath._
- **sheldon-03**: If Batman were bitten by a radioactive Man-Bat, and then fought crime disguised as Man-Bat, would he be Man-Bat-Man-Bat-Man or simply Man-Bat-Man-Bat-Batman? He doesn't wear the Batman suit underneath.  
  _Same question, with Penny's question answered: no, the suit is gone._
- **sheldon-04**: If Batman becomes Man-Bat and then fights crime as Man-Bat, what is his name?  
  _Paraphrase: turning into Man-Bat instead of a bite, and 'fights crime as' instead of 'disguised as'._
- **sheldon-05**: If Batman is bitten by Man-Bat and fights crime as Man-Bat, what is his new name?  
  _Radioactivity is never stated, so the closed-world assumption says the bite does nothing._
- **sheldon-06**: Batman gets bitten by a radioactive Man-Bat. Later he patrols Gotham in a Man-Bat costume. What is his name now?  
  _Free-form paraphrase that no generator template produces._
- **sheldon-07**: What if an ordinary Man-Bat bit Batman, and he then fought crime disguised as Man-Bat?  
  _Active voice and an ordinary bite: no mutation, so only the disguise counts._
- **sheldon-08**: What would you call a Man-Bat who dresses as a man?  
  _Sheldon's first question in the episode, before the bedroom scene._
- **sheldon-09**: If a man were bitten by a radioactive spider, what would he be called?  
  _Spider-Man's origin story: the naming rule recovers a known hero._
- **sheldon-10**: Suppose Batman is bitten by a radioactive spider and still wears his suit underneath. What is he called?  
  _The suit assumption stated inside the same sentence as the events._

| Riddle | Expected | KR (spaCy + reasoner) | Memorizer (lookup table) | T5 (t5-sheldon) | T5 (t5-scratch) |
|---|---|---|---|---|---|
| sheldon-01 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Spider-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ suit on: Man-Bat-Man-Batman; suit off: Man-Bat-Man |
| sheldon-02 | Man-Bat-Man-Bat-Batman | ✓ Man-Bat-Man-Bat-Batman | ✗ Spider-Man | ✓ Man-Bat-Man-Bat-Batman | ✗ suit on: Man-Bat-Man-Batman; suit off: Man-Bat-Man |
| sheldon-03 | Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Man | ✗ Spider-Man | ✓ Man-Bat-Man-Bat-Man | ✗ suit on: Man-Bat-Man-Batman; suit off: Man-Bat-Man |
| sheldon-04 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Spider-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ suit on: Man-Bat-Man-Batman; suit off: Man-Man-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-Bat-B |
| sheldon-05 | Man-Bat-Batman | ✓ Man-Bat-Batman | ✗ Spider-Man | ✓ Man-Bat-Batman | ✗ Batman |
| sheldon-06 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Spider-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ suit on: Man-Bat-Man-Batman; suit off: Man-Bat-Man |
| sheldon-07 | Man-Bat-Batman | ✓ Man-Bat-Batman | ✗ Spider-Man | ✓ Man-Bat-Batman | ✗ Man-Bat-Man-Batman |
| sheldon-08 | Man-Man-Bat | ✓ Man-Man-Bat | ✗ Spider-Man | ✗ Man-Bat | ✗ Man-Bat-Man |
| sheldon-09 | Spider-Man | ✓ Spider-Man | ✓ Spider-Man | ✓ Spider-Man | ✓ Spider-Man |
| sheldon-10 | Spider-Batman | ✓ Spider-Batman | ✗ Spider-Man | ✗ suit on: Spider-Batman; suit off: Spider-Man | ✗ suit on: Spider-Batman; suit off: Spider-Man |
