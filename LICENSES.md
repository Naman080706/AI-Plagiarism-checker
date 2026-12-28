# Model and dataset licenses

Checked 28 December 2026. If the app is ever sold, check every row again.

| What | Used for | License | Source |
|---|---|---|---|
| RAID | Detector training and test, plagiarism checker test | MIT | https://huggingface.co/datasets/liamdugan/raid |
| PERSUADE 2.0 (Crossley et al., 2024) | Student essays, grades 6 to 12 | CC BY 4.0, stated in the authors' repository | https://github.com/scrosseye/persuade_corpus_2.0 |
| ELLIPSE (Crossley et al., 2023) | Essays by non-native English writers, grades 8 to 12 | CC BY 4.0 | https://github.com/scrosseye/ELLIPSE-Corpus |
| AI essays from "The signs that tell on students" (DropSlop Research, 2026) | 600 essays by four current AI models | CC BY 4.0 | https://doi.org/10.5281/zenodo.25022961 |
| ModernBERT-base | Detector candidate (not kept) | Apache-2.0 | https://huggingface.co/answerdotai/ModernBERT-base |
| DeBERTa-v3-base | Detector (kept) | MIT | https://huggingface.co/microsoft/deberta-v3-base |
| all-MiniLM-L6-v2 | Sentence embeddings for reworded copies | Apache-2.0 | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 |
| nli-deberta-v3-small (Sentence Transformers) | Meaning check for reworded copies | Apache-2.0 | https://huggingface.co/cross-encoder/nli-deberta-v3-small |
| Webis-CPC-11 (Burrows, Potthast, Stein, 2013) | Test of the plagiarism checker: passages reworded by people | CC BY 4.0 | https://doi.org/10.5281/zenodo.3251771 |
| Qwen3-4B-Instruct-2507 | Humanizer: writes the rewrites | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| deberta-base-long-nli (Sileo) | Meaning check for rewrites, compared but not kept | Apache-2.0 | https://huggingface.co/tasksource/deberta-base-long-nli |
| ModernBERT-large-nli (Sileo) | Meaning check for rewrites, compared but not kept | Apache-2.0 | https://huggingface.co/tasksource/ModernBERT-large-nli |
| DeBERTa-v3-large-mnli-fever-anli-ling-wanli (Laurer) | Meaning check for rewrites | MIT | https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli |
| Fast-DetectGPT (Bao et al., 2024) | Method of the held-out test detector | MIT | https://github.com/baoguangsheng/fast-detect-gpt |
| GPT-Neo 2.7B | Model behind the held-out test detector | MIT | https://huggingface.co/EleutherAI/gpt-neo-2.7B |
| Wikipedia, English, dump of 1 November 2023 | Built-in collection of the plagiarism checker: about 50,000 key articles | CC BY-SA 4.0 since June 2023 (the dataset page still says 3.0) and GFDL | https://huggingface.co/datasets/wikimedia/wikipedia |
| Common Pile: LibreTexts, Pressbooks, OER Commons (filtered) | Built-in collection: open textbooks and lessons | Each page has its own: CC BY, CC BY-SA, CC0, GFDL or public domain. It is stored and shown with the source | https://huggingface.co/common-pile |

PERSUADE is downloaded from the copy at https://huggingface.co/datasets/nlpatunt/D_persuade_2. That page states no
license of its own. The authors' files are on Google Drive, which is awkward to download from a script.

CC BY 4.0 requires credit wherever the data or work built from it is shared.
