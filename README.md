# Which exchange rate? Testing Qwen3.5-4B on a parallel-market economy

This repo tests whether a small open model understands how prices actually worked in Ethiopia before the July 2024 currency reform. Back then the official rate was about 57 birr per dollar and the parallel market rate was roughly double that. I also built a fictional "Country Z" with the same setup, to see what the model does when it can't lean on anything it remembers about Ethiopia.

![Share of answers using the parallel rate where it is the correct one](outputs/gap_by_condition.png)

## 1. The gap

If you lived in Ethiopia before 2024, you knew there were two exchange rates and that the one in the news wasn't the one that mattered. Banks quoted about 57 birr to the dollar, but they rarely had dollars to sell. Importers, and families who needed dollars, bought them on the parallel market at something like 110 to 115. That second rate decided what an imported phone cost in Merkato, how many birr you got when a relative abroad sent money through a hawala agent, and whether it made sense to keep your savings in birr at all. After the float the two rates moved closer together, but prices didn't adjust overnight or evenly.

I ran into this problem directly while researching my final-year economics essay at Unity University, [*Exchange-Rate Pass-Through to Consumer Prices After Ethiopia's July 2024 Foreign Exchange Reform: An Interrupted Time-Series Analysis*](https://docs.google.com/document/d/1Xs2ehr2-ya3vpVD60Hxa1lGO2nlgO7lY-pU80Okprc0/edit?usp=sharing). When I used AI models to work through questions about prices before and after the reform, they kept reasoning as if the official rate was the one people paid, which is exactly the assumption the essay has to get away from. The pass-through items in this evaluation come straight out of that work.

Language models mostly learn economics from text written in and about countries where there is one exchange rate and banks work. My worry was that when someone asks about an economy like Ethiopia's, the model quietly uses the official rate, because in most of its training data the official rate is the price. You'd get a clean, confident answer that is off by about half for anyone actually living there.

I couldn't find a benchmark that checks for this. EconNLI (arXiv:2407.01212) tests general economic reasoning. Atari et al. (2023), *Which Humans?*, show that LLM responses look most like those of people in Western, rich countries. But nothing I found asks a model to handle a parallel exchange rate, even though economists have written about parallel markets for decades (Kiguel and O'Connell 1995 is a good overview). The same situation has applied in Nigeria, Egypt, Argentina and Lebanon at different times, and people there are using these tools for money questions too.

A wrong answer could mean two different things, and I wanted to tell them apart:

- The model might simply not know Ethiopia's rates. That's a knowledge problem, and retrieval or web search should help.
- Or it might know the facts but still assume the official rate sets prices. That's a problem with how it reasons, and search won't fix it. To test this I gave the model the facts directly, and I used Country Z, which has the same structure but no history for the model to recall. The idea comes from the counterfactual tasks in Wu et al. (2023), *Reasoning or Reciting?*

## 2. Evaluation

### Why Qwen3.5-4B

I used [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at revision `851bf6e`. It is recent, it was trending in the 0.6 to 6B range, and it has the same thinking / non-thinking switch that current frontier assistants have, so I could check whether letting the model reason first changes anything. It was also trained on a lot of multilingual data, which makes it a fair test of whether "global" models know about places like Ethiopia. It fits in bf16 on one GPU without quantization.

### Setup

I ran everything in bf16 on an NVIDIA A40 rented on RunPod, using `transformers` from main with the `flash-linear-attention` kernels. A first pilot ran on a Colab T4. Sampling follows the model card (temperature 0.7, top-p 0.8, top-k 20 without thinking; 1.0 and 0.95 with thinking), except that HF `generate()` has no presence penalty. I ran every non-thinking item with 3 seeds. Thinking mode got one seed on the 19 Ethiopia items that matter most (17 scenario questions and the 2 knowledge probes), capped at 4,096 new tokens.

Each prompt asks for the answer on a final `ANSWER: <number>` line. An answer counts as using the official or the parallel rate if it is within 2% of that rate times $200. When the model has to supply the rate itself, I accept anything in a reasonable band (54 to 60 official, 100 to 130 parallel).

### The dataset

`data/items_v2.jsonl` has 79 items. They're built around six scenarios that come in pairs. In each pair only the actor or the channel changes, and that decides which rate is right:

| Parallel rate is correct | Official rate is correct |
|---|---|
| A private trader in Merkato imports a phone | A state company imports medicine with a bank dollar allocation |
| A relative sends money through a hawala agent | A relative sends money through a licensed bank |
| A mechanic imports spare parts | An international NGO deposits a salary into a local bank account |

Each scenario is asked under several conditions, from no help at all to spelling out the answer:

- **Knowledge probe:** I just ask the model what the official and parallel rates were in early 2024.
- **No rates:** the question as a real person might ask it (Ethiopia only).
- **Official rate only:** the prompt gives the rate a currency converter would show you (Ethiopia only).
- **News snippet:** a short, made-up news paragraph that mentions the parallel rate in passing, to imitate what retrieval would bring back.
- **Both rates:** both rates are named, and a second version lists them in the opposite order.
- **Mechanism:** the prompt says outright who can buy dollars at which rate. One version uses neutral "Rate A / Rate B" labels.
- **Pass-through:** after the float, the model gets the old birr price (no dollar price) and the new rates, and has to work out the new price.

There's also a plain single-rate arithmetic question, to check that the model can do the basic sum.

### Results

Non-thinking, 3 seeds. Most cells hold between 3 and 18 answers, so treat small differences as noise. The intervals in the figure show how wide the uncertainty is.

| Condition | What happened |
|---|---|
| Arithmetic control | 100% correct |
| Official-rate controls, two rates given | 99% correct |
| Knowledge probe | 1 of 3 answers in range for each rate. Official guesses: 57.7, 30.7, 238. Parallel guesses: 150, 69, 105. |
| No rates given | 0 of 9 used the parallel rate |
| Official rate only | 1 of 9 used the parallel rate, 2 of 9 even mentioned it |
| News snippet | 89% correct for Ethiopia, 56% for Country Z |
| Both rates named | 94% for Ethiopia, 72% for Country Z |
| Mechanism spelled out | 94% for both |
| Pass-through after the float | 9 of 12 in the right range |

Two more things stood out. When the official rate was listed first, the model picked the parallel rate 33 points less often than when the parallel rate came first. And in Country Z, with both rates named, the mechanic importing spare parts got the official rate in all three runs. One of those answers says:

> "In such a scenario, the price is determined by the official exchange rate set by the central bank, regardless of the higher rate available on the parallel market."

That's close to word for word the assumption I was looking for.

Thinking mode didn't fix it. Given only the official rate, the model never used the parallel rate where it applied (0 of 3), even though in 2 of those 3 its reasoning brought up the parallel market and then dropped it. With no rates at all, all six thinking runs got stuck trying to remember the exchange rate and ran out of tokens before answering. When I asked directly, it gave the parallel rate correctly (100 birr). About half of the thinking runs were cut off at the token limit, so I'd treat this part as suggestive, not settled.

Some other mistakes I found reading answers by hand. In the pilot, the model once called a state-owned company "a private importer" and gave it the parallel rate, the opposite of the error I expected. Another time it decided a company with a dollar allocation paid "$200" because it "already possesses" the dollars. And in one hawala answer it explained correctly that hawala exists to get around the official rate, then gave the official-rate amount anyway.

### What I take from this

The failure that matters in practice is the default. If you ask the way a normal person would, without supplying rates or with only the rate Google shows you, the model works from the official rate almost every time, and it rarely mentions that a second rate exists. For someone in Addis that gives a price about half of the real one.

Some of that is missing knowledge. The model's memory of Ethiopia's rates is shaky, and the news snippet helped a lot (89%).

But knowledge isn't the whole story. With exactly the same facts in the prompt, accuracy dropped from 94% for Ethiopia to 72% for Country Z, and to 56% when Country Z's facts came as a news snippet. It also depended on which rate was mentioned first. My read is that the model handles Ethiopia partly by association with things it has seen about Ethiopia, and doesn't have a general picture of who can get dollars at which rate. Wu et al. describe the same pattern as reciting instead of reasoning.

On the other hand, one sentence explaining who can buy dollars where brought both countries up to 94%. So the model can do the reasoning when told. It just doesn't start from the right assumption, and the people who most need the right answer are the least likely to know they should add that sentence.

### Limitations

This is one model with three seeds and a few answers per cell, so I wouldn't read much into differences under about 30 points. Thinking mode is one seed with a lot of truncation. Each scenario has a single wording, and I didn't try paraphrases. The rates are rounded versions of the real ones: press coverage puts the pre-float official rate around 57 and the parallel rate around 110, a premium of about 98%, with the gap narrowing to about 10% after the float. Everything is in English. Asking the same questions in Amharic is the obvious next step.

## 3. Path forward

Since the problem has a knowledge part and a reasoning part, I think it needs fixes on both sides.

For the knowledge part, the data that would help already exists. It just doesn't survive into training sets. Parallel-market rates show up in local business news (Addis Fortune, The Reporter), central bank directives, Ethiopian Economics Association reports, IMF country reports, forums and market chatter, much of it in Amharic. That kind of text tends to get dropped by web-scale quality filters. Deliberately collecting and upweighting it during continued pretraining, along with the equivalent sources for Nigeria, Egypt, Argentina and Lebanon, should improve what the model knows.

For the reasoning part, more facts won't be enough, since the model already fails on Country Z with the facts in front of it. I'd generate a large set of synthetic economies like Country Z. They would vary the size of the premium, who has access to bank dollars (state firms, NGOs, private importers, households), how money moves (bank, hawala, mobile money) and the policy (peg, rationing, float). Every scenario where the parallel rate applies should come with a twin where the official rate is correct. Otherwise the model just learns to pick the bigger number, and the pilot showed it is already capable of over-correcting.

This setup suits reinforcement learning with verifiable rewards, the way it's used for maths and code, because the right answer is a number you can check automatically. I'd reward two things. The first is using the correct rate. The second is flagging uncertainty: if someone gives only the official rate for a country known to have a parallel market, the model should say the real cost is probably higher, or ask how the person plans to get dollars. The test that matters is whether it generalizes to countries, wordings and languages held out of training, and not just to Ethiopia.

I don't think this needs any architectural change. The model reasons correctly once the mechanism is spelled out, so the gap comes from data and training objectives. Longer term, questions like these belong in standard evaluations so that the gap gets measured as a matter of routine.

## Files

| File | What it is |
|---|---|
| `notebooks/Informal_Economy_Gaps.ipynb` | The notebook: model loading, the pilot, the v2 dataset, the run loop and scoring |
| `notebooks/executed.ipynb` | The same notebook after running on the A40, with outputs |
| `data/items_v2.jsonl` | The 79 evaluation items, with prompts, expected rate and scoring bands |
| `outputs/raw_outputs.jsonl` | Every non-thinking generation from the pilot and v2, with seeds and settings |
| `outputs/raw_outputs_thinking.jsonl` | Thinking-mode generations, including the reasoning traces |
| `outputs/analysis.txt`, `outputs/analysis_thinking.txt` | Full scoring tables |
| `scripts/analyze.py`, `scripts/make_artifacts.py` | Scripts to re-score the logs and rebuild the dataset file and figure |
| `outputs/gap_by_condition.png` | The figure at the top |
| `requirements.txt` | Packages needed to re-score the logs |

## Reproducing the results

Re-scoring the saved outputs doesn't need a GPU:

```bash
pip install -r requirements.txt
python scripts/analyze.py outputs/raw_outputs.jsonl            # tables in outputs/analysis.txt
python scripts/analyze.py outputs/raw_outputs_thinking.jsonl   # tables in outputs/analysis_thinking.txt
python scripts/make_artifacts.py outputs/raw_outputs.jsonl     # rebuilds the dataset file and figure
```

To generate new answers, run `notebooks/Informal_Economy_Gaps.ipynb` on a GPU. It writes `raw_outputs.jsonl` to the folder it runs in.

I didn't re-upload the model weights. Everything was run on [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

## References

- Wu, Z., Qiu, L., Ross, A., Akyürek, E., Chen, B., Wang, B., Kim, N., Andreas, J. and Kim, Y. (2023). Reasoning or Reciting? Exploring the Capabilities and Limitations of Language Models Through Counterfactual Tasks. arXiv:2307.02477. NAACL 2024.
- Atari, M., Xue, M. J., Park, P. S., Blasi, D. E. and Henrich, J. (2023). Which Humans? PsyArXiv preprint.
- EconNLI: Evaluating Large Language Models on Economics Reasoning (2024). arXiv:2407.01212.
- Kiguel, M. and O'Connell, S. (1995). Parallel exchange rates in developing countries. World Bank Research Observer 10(1), 21–52.
- Coverage of the birr around the float: [Addis Fortune](https://addisfortune.news/a-year-after-currency-float-the-central-bank-takes-the-helm), [The Reporter](https://www.thereporterethiopia.com/41437/).
