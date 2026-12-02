# Which vision model looks at a region

Label analysis crops a region of the page and asks a vision model about it
(`app/agents/label_analysis_agent.py`). The provider offers six models that
take images. Five can be used for this: glm-5.3-flash thinks however it is
asked, and with label analysis's token budget returns no answer
(`provider_thinking.thinks_regardless`). This folder holds the comparison
that chose `LABEL_VISUAL_MODEL` and its fallback.

## The result (2026-12-02)

Each model was asked "What is the illustration depicting?" of 19 pictures
cropped from manuscripts, through the agent itself: the same prompt
(`describe_visually`, no page text) and the same crop preparation the
workspace uses. One answer per picture and model.

| model | names the subject | describes it, names none | names another subject | failed | seconds, median / longest |
|---|---|---|---|---|---|
| **gemma-4-31b-it** | **16** | 2 | **1** | 0 | 5.5 / 7.1 |
| qwen3.5-397b-a17b | 14 | 3 | 2 | 0 | 5.2 / 11.5 |
| qwen3.6-35b-a3b | 14 | 1 | 4 | 0 | 2.3 / 4.0 |
| qwen3-omni-30b-a3b-instruct | 10 | 3 | 5 | 1 | 2.75 / 3.9 |
| qwen3.8-27b | 9 | 1 | 7 | 2 | 12.0 / 16.0 |

gemma-4-31b-it is the default and qwen3.5-397b-a17b the fallback: it is of
another family, and after gemma it names the fewest subjects wrongly.
`tests/test_vision_model_choice.py` holds the two defaults to `results.json`.

What the answers got wrong, read:

- **The Last Judgment** (Christ on the rainbow with the sword and the lily,
  the dead rising) was named by none: a Man of Sorrows, the Crucifixion
  (twice), the Harrowing of Hell, the Resurrection.
- **St Christopher** was named by none: three described a man wading with a
  haloed child and stopped there; the other two saw the calling of the
  disciples and Christ walking on the water.
- **A Pieta inside an initial**, cropped from a folio a reader asked about,
  was called a Virgin and Child by every model but gemma. This is the
  answer that started the comparison. A larger Pieta from another
  manuscript was named by all four models that answered.
- **St John with his chalice**, from the same folio, was named by none
  without the page's text: all described a kneeling figure with a cup.
  With the page's text beside the crop (`page_text`), the default model of
  the day named him from the rubric "Ad sanctum iohannem euangelistam".
  The page's text matters as much as the model.
- The two failures of qwen3.8-27b were the provider's timeouts inside the
  agent's 30 seconds; qwen3-omni's was an answer of one cut-off word.

## How far this goes

Nineteen pictures, one answer each, one question, the scenes of a Book of
Hours. A difference of two pictures between the first and the second is a
reason to choose one, not a proof that it is better; the gap to the last
two is wide enough to be one. Nothing here measures the other things label
analysis does (the letter of an initial, a border, a diagram, music).

## The pictures and the key

- `manifest.json`: 18 pictures from Wikimedia Commons, each with its title,
  its page there, its licence (Public domain or CC0) and the SHA-256 of the
  700-pixel-wide file that was used. One, a panel painting found by the
  search for St Catherine, was left out: 17 were used. The images are not in
  the repository; `fetch_set.py` downloads them again (it waits between
  requests: Commons answers 429 to a quick series).
- Two more crops come from a folio a reader of the deployed site asked
  about. They are not in the repository.
- `regions.json`: where the layout model put the picture on each image
  (`find_regions.py`, against a running ArchAI). It marked an illustration
  on all 17, between 6% and 86% of the image; that crop is what the models
  saw.
- `answer_key.json`: what each picture shows, as terms taken from its
  caption on Commons. The key of the reader's two crops is from the
  rubrics on their page.
- `read_by_hand.json`: every answer that did not hold its key's terms was
  read and classed (described without a name, or named as something else),
  and every answer that did was checked at the sentence that names the
  subject; two that held a term by accident ("shepherd's crook" in an answer
  about Cain and Abel) were classed wrong. The reading was done by Claude,
  an AI model, on 2026-12-02, not by a person: the file gives what each
  answer said, so that it can be checked.
- `results.json`: the table above, for the test.

## Running it again

```bash
cd archai/backend/eval/vision
python fetch_set.py                               # the pictures, into images/
python find_regions.py http://127.0.0.1:3000      # the crops, into crops/
cd ../..                                          # archai/backend, with the provider key in the environment
PYTHONPATH="$PWD" python eval/vision/run_models.py eval/vision gemma-4-31b-it qwen3.5-397b-a17b
cd eval/vision && python score.py
```

`run_models.py` sends one request per picture and model, 1.3 s apart (the
provider allows 10 in 10 seconds, 400 an hour and 800 a day per key), and
appends to `answers_<model>.jsonl`; a second run asks only what is missing.
The answers of 2026-12-02 are kept outside the repository.
