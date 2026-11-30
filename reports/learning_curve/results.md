# Results

Exact match (%), higher is better. Case, spaces and hyphens are ignored. A riddle whose answer depends on Penny's question only counts if *both* answers are right.

| System | Sheldon set (n=10) | test_iid (n=1000) | test_combo (n=500) | test_long (n=500) |
|---|---:|---:|---:|---:|
| T5 (t5-5k) | 40.0 | 84.4 | 66.8 | 48.8 |
| T5 (t5-10k) | 50.0 | 95.8 | 85.2 | 61.6 |
| T5 (t5-sheldon) | 80.0 | 99.9 | 99.6 | 58.6 |
| T5 (t5-40k) | 80.0 | 100.0 | 91.0 | 53.2 |

## Riddles where Penny's question decides the answer

Exact match (%) on the riddles whose correct answer is `suit on: …; suit off: …`.

| System | test_iid | test_combo | test_long |
|---|---:|---:|---:|
| T5 (t5-5k) | 58.3 (n=108) | 57.8 (n=128) | 30.0 (n=90) |
| T5 (t5-10k) | 96.3 (n=108) | 71.1 (n=128) | 44.4 (n=90) |
| T5 (t5-sheldon) | 100.0 (n=108) | 100.0 (n=128) | 36.7 (n=90) |
| T5 (t5-40k) | 100.0 (n=108) | 78.1 (n=128) | 28.9 (n=90) |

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

| Riddle | Expected | T5 (t5-5k) | T5 (t5-10k) | T5 (t5-sheldon) | T5 (t5-40k) |
|---|---|---|---|---|---|
| sheldon-01 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man |
| sheldon-02 | Man-Bat-Man-Bat-Batman | ✗ Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Batman | ✓ Man-Bat-Man-Bat-Batman | ✓ Man-Bat-Man-Bat-Batman |
| sheldon-03 | Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Man | ✓ Man-Bat-Man-Bat-Man |
| sheldon-04 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Man-Bat-Man-Bat-Batman | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man |
| sheldon-05 | Man-Bat-Batman | ✓ Man-Bat-Batman | ✗ suit on: Man-Bat-Batman; suit off: Man-Bat-Man | ✓ Man-Bat-Batman | ✓ Man-Bat-Batman |
| sheldon-06 | suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✗ Man-Bat-Man-Bat-Batman | ✗ Man-Bat-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man | ✓ suit on: Man-Bat-Man-Bat-Batman; suit off: Man-Bat-Man-Bat-Man |
| sheldon-07 | Man-Bat-Batman | ✗ Man-Bat-Man-Bat-Man-Bat-Man | ✗ Man-Bat-Man-Bat-Man | ✓ Man-Bat-Batman | ✗ Man-Bat-Bat-Man-Bat |
| sheldon-08 | Man-Man-Bat | ✗ Man-Bat-Man | ✗ Man-Bat | ✗ Man-Bat | ✓ Man-Man-Bat |
| sheldon-09 | Spider-Man | ✓ Spider-Man | ✓ Spider-Man | ✓ Spider-Man | ✓ Spider-Man |
| sheldon-10 | Spider-Batman | ✓ Spider-Batman | ✗ suit on: Spider-Batman; suit off: Spider-Man | ✗ suit on: Spider-Batman; suit off: Spider-Man | ✗ suit on: Spider-Batman; suit off: Spider-Man |
