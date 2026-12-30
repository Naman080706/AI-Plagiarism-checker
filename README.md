# AI and plagiarism checker

A web page that checks a text for AI writing, checks it for plagiarism against Wikipedia and open textbooks, and
rewrites it in a human voice. Everything runs on this computer.

## Start the app

In Command Prompt, in this folder (set up the environment first, see "Set up"):

```
%USERPROFILE%\.venvs\ai-checker\Scripts\python -m uvicorn app.main:app
```

Then open http://localhost:8000. Rewriting needs an NVIDIA GPU with 6 GB of memory to be usable.

The plagiarism check compares a text with a built-in collection on this computer (see "Set up") and with any sources you
add on the page, which are kept in `data/library.db` and `data/library.faiss`. It does not check ordinary websites.

Paste a text or open a PDF, DOCX or TXT file, then choose a check. You can download every rewrite as Word and as PDF:

- **Word, from an opened Word file:** the same document with new body text. Headings, tables, pictures and the reference
  list stay as they are.
- **Everything else:** a new, plainly laid out file with the text and headings. Pictures, tables and the layout are lost,
  so open the Word version if you have it.

A text can have up to 300,000 characters, about 50,000 words, and a file up to 50 MB. The AI check and rewriting need at
least 100 words.

### For a few other people

Set `ACCESS_CODE` before you start the app, in the same Command Prompt:

```
set ACCESS_CODE=a-long-code-of-your-own
```

The browser then asks every visitor for a user name (anything) and a password (the code). Texts and files are not stored,
sources cannot be added, and your own sources are neither shown nor searched. Checks and rewrites run one at a time.

The app still answers only to this computer. To let others in, it needs a tunnel or proxy that adds HTTPS, without which
the code can be read on the way, and that sends the host name `localhost`.

## Set up

```
python -m venv %USERPROFILE%\.venvs\ai-checker
%USERPROFILE%\.venvs\ai-checker\Scripts\activate
pip install -r requirements.txt
```

Use a separate environment: older packages such as `peft` in a shared one break this version of `transformers`.
It sits outside this folder so OneDrive does not sync it.

The app also needs the trained detector: unzip `detector-model.zip` into `data/models/detector/`, so that
`data/models/detector/metrics.json` exists. `report.md` in the same folder has its test results.

Download the other models once (about 10 GB). After that the app works without internet:

```
python -c "from humanizer.rewrite import *; judge(['a'], ['a']); meaning('A b.', ['A b.']); writer()"
```

Make the built-in collection once: 48,700 key Wikipedia articles and 99,600 pages of open textbooks. It downloads them and
prepares them for searching, which takes about two hours with a GPU. You can stop it and start it again. It takes 8 GB in
`%USERPROFILE%\.ai-checker\`, outside this folder so OneDrive does not upload it:

```
python -m plagiarism.collection
```

Afterwards you can delete the `downloads` folder in there. Restart the app to use the collection.

## Measure

```
python -m pytest                       tests of the code
python -m plagiarism.evaluate          planted copies: what the plagiarism checker finds
python -m humanizer.evaluate write     rewrites 100 AI essays (slow, can be stopped and started again)
python -m humanizer.evaluate measure   pass rates on both detectors, and the page for the review by hand
```

After installing another rewriter, name a new folder in the last two commands, for example `write data/humanizer-v2`.
Otherwise the rewrites made earlier are measured again.

Two trained rewriters on the same 40 AI essays, which neither was trained on or chosen with (December 2026):

| | In use | Trained to avoid slang |
|---|---|---|
| Essays with a rewrite that passed the checks | 30 of 40 | 30 of 40 |
| Not called AI by Fast-DetectGPT, which was never used to choose (23 of 40 before) | 36 of 40 | 35 of 40 |
| Not called Likely AI by this app's own detector (0 of 40 before) | 2 of 40 | 0 of 40 |
| Slang words added per 1,000 words | 5.4 | 0.1 |

So this app still calls almost every rewrite Likely AI. How often the meaning is kept has not been measured yet: that
needs a person to go through `review.html`, so read a rewrite before you use it.

## Train the detector on Kaggle

1. Sign in at kaggle.com. In **Settings**, verify your phone number. Kaggle needs this for GPUs and internet access.
2. Choose **Create > New Notebook**, then **File > Import Notebook**, and upload `notebooks/train_detector.ipynb`.
3. In the right-hand panel set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
4. Choose **Save Version > Save & Run All (Commit)**. You can close the tab while it runs.
5. When it finishes, open that version. The two test reports are at the bottom of the page.
6. In its **Output** tab, download `detector-model.zip`.
7. Unzip it as described under "Set up".

## Train the rewriter on Kaggle

Do this after the detector. It takes up to about 8 of the 30 free GPU hours a week.

1. Choose **Create > New Notebook**, then **File > Import Notebook**, and upload `notebooks/train_rewriter.ipynb`.
2. In the right-hand panel choose **Add Input > Your Work > Notebooks** and add the notebook that trained the detector.
   If you no longer have it, choose **Upload > New Dataset** instead, upload `detector-model.zip` and keep it private.
3. Set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
4. Choose **Save Version > Save & Run All (Commit)**. You can close the tab while it runs. It first tries every step on a
   few texts, so most problems stop it within about 30 minutes.
   If it breaks off later, add this notebook's own output under **Add Input** and run it again: it goes on after the last
   finished round. After a change to the prompt or to how rewrites are scored, remove that input to start from scratch.
5. When it finishes, open that version. The reports are at the bottom of the page.
6. In its **Output** tab, download `rewriter.zip` and `test.zip`.
7. Unzip `rewriter.zip` into `data/models/rewriter/`, so that `data/models/rewriter/adapter_config.json` exists, and
   restart the app. It then uses the trained rewriter. If that file is missing, training did not help.
   To go back, move that folder out of `data/models/`.

After any change in `detector/`, `plagiarism/` or `humanizer/`, run `python notebooks/build.py`, because the notebooks
carry a copy of that code.
