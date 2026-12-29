<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://epistegraph.com/images/name-sky-black.png">
  <img src="https://epistegraph.com/images/name-sky-white.png" alt="The name epistegraph, written in the nodes and links of a wide graph">
</picture>

# Epistegraph

I study from books, papers, lecture notes and my own code, and when I have a question I want to read the passages that settle it myself. Epistegraph finds those passages and puts them in the order in which they build on each other. The reasoning stays with you.

Ask why a motor turns, and you get the passage that says it, then the passage with the law it uses, then the one that defines the field in that law. That chain is the epistegraph. You can read it from the foundations up to your question, or open it from the question down.

A language model picks and connects the passages. Nothing it writes about them is shown including answers, summaries, explanations. You can write down your own reasoning, and Epistegraph puts your sources beside it. It does not tell you whether you are right or wrong.

<table>
<tr>
<td width="50%">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://epistegraph.com/images/screen-reading-black.png">
  <img src="https://epistegraph.com/images/screen-reading-white.png" alt="A passage with a bar beside it. Above it, in pale, stands the passage that led there, and below it the one that its marked words lead to">
</picture>

</td>
<td width="50%">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://epistegraph.com/images/screen-tree-black.png">
  <img src="https://epistegraph.com/images/screen-tree-white.png" alt="The question, the passages below it, and the phrases that lead from one passage to the next, as lines that fold">
</picture>

</td>
</tr>
<tr>
<td><b>Reading.</b> The text you read has a bar beside it. Above is what you came through, below what its marked words lead to.</td>
<td><b>The whole tree.</b> Ctrl+T shows everything you asked and found, with your place in it.</td>
</tr>
</table>

The passages are from [Basic Analysis I](https://www.jirka.org/ra/) by Jiří Lebl, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), as are the pictures of them.

## Start

You need [uv](https://docs.astral.sh/uv/) and a terminal:

```bash
uv tool install epistegraph
epistegraph tui
```

On the first start it offers to put two small models on your computer, 1.3 GB, and Docling, which reads PDF, Office, web and e-book files, 2 to 3 GB, or about 8 GB with an NVIDIA graphics card. While they are downloaded, you choose the model that reads. Then `/add` reads your first files.

The same without the screen:

```bash
epistegraph models setup               # asks before each download, --without-pdf leaves out Docling
epistegraph add ~/books/*.pdf ~/dev/project
```

The model that reads can run on your own computer, or use a plan that you already have, or a key:

```bash
epistegraph login ollama                           # the address of a server: ollama:MODEL
epistegraph login openai                           # a key: openai:MODEL
epistegraph login openai-chatgpt                   # a ChatGPT plan: openai-chatgpt:MODEL
epistegraph set read_model claude-agent:MODEL      # the sign-in of Claude Code
```

`uv tool upgrade epistegraph` brings a newer version. The [website](https://epistegraph.com) shows the screen, and the [wiki](https://github.com/lprsrts/epistegraph/wiki) has a guide for each part, how the search works, and what was measured.

## On the screen

Type a question and press Enter. Type `/` for the commands. The closest one stays on top even when you mistype it. These are the ones you will use most:

| Command | What it does |
| --- | --- |
| `/reason` | write your own reasoning, with your sources beside it |
| `/open` | everything you left open: phrases without a passage, questions you did not reason about |
| `/library` | search only in some sources, for a course, an exam or a topic |
| `/compute` | an integral, a differential equation, a matrix |
| `/add`, `/sources` | read more files, look after those that are there |
| `/models` | what each model does, where it runs, whether it works |
| `/theme` | the colours of the screen, shown as you go through the list |

`/help` shows the others, and `?` every key. Everything you ask grows one tree, and you read it in one column: what you came through stands above, the text that you read has a bar beside it, and below stands what its marked words lead to.

| Key | What it does |
| --- | --- |
| Space | reads on: to the next passage that you have not read, up to three deep, and at the end to a line for your own words. When you went back or marked another line, it goes on from there |
| Up, Down | choose other words of the text, or another line. In a long text they scroll |
| Right | reads what stands below. On words without a passage, looks for one that gives it: press it on several, and they are looked for together. When everything is read, it leads to the first words that are still open |
| Left, Home | back up, and back to the question |
| any letter | starts a question about the text that you read |
| Tab | turns the line between a question and your own reasoning |
| Enter | sends the line. When it is empty, opens the source: the page of a PDF or a wiki article in the browser, the line of any other file in Zed, VS Code, Cursor or Sublime Text |
| Ctrl+K | notes the passage as known, or takes that back |
| Ctrl+D | removes the text that you read, or the marked line of a list, with what hangs only below it. A passage does not come back for the same words when you look for them again |
| Ctrl+Z | brings back what you removed, one after the other, until you leave |
| Ctrl+T | shows the whole tree. Type to find a text in it |
| Ctrl+N | goes to the top, where the next question stands on its own |
| Ctrl+O | lists your earlier questions |
| Escape | clears the line, closes a list, or stops the search. What was found until then is kept |

Every passage is a place to go on from, also one that stands beside your reasoning: ask about it, write about it, and do the same with the passages that this brings, as deep as you like. A search goes on when you walk away from it, and what it finds waits where you asked.

A question can go on from what you see, so "why?" is enough. Everything you find is kept until you remove it. That takes it out of this one search: your sources, your other searches and what you marked as known stay as they are.

The colours mean the same in every theme: one for the words that lead to a passage, one for what is missing, and one for what you wrote yourself. By default the screen takes the background and the colours of your terminal, also when it is transparent, and follows it when it turns dark or light. `/theme` changes that: choose one theme for always, or under `auto when dark` and `auto when light` one for each, such as `night` and `paper`, the colours of the owl.

In Ghostty and kitty, passages of a PDF file appear as they are printed, with their formulas. Other terminals show the text, where formulas are often broken. Enter opens the page.

## Without the screen

```bash
epistegraph ask "Why ...?"              # the passages, in the order to read them
epistegraph ask --after 3 "But ...?"    # go on from search 3
epistegraph reason 3 "I think ..."      # your reasoning on search 3
epistegraph ask --after 3 --on 5 "why?" # about passage 5 of search 3, as `show` numbers it
epistegraph show 3 --json               # the whole search, for another program
epistegraph searches --remove 3 7       # for good, with what was asked from them
epistegraph add                         # what is new in the folders you added
epistegraph compute "integrate(x**3/(exp(x) - 1), (x, 0, oo))"
```

`epistegraph --help` lists the rest.

## How a search goes

```mermaid
flowchart TD
    files["Sources: PDF, Office, web, text, code, wikis"] -->|"add"| passages["Passages, one per paragraph"]
    passages -->|"build"| map["Map: one vector per passage"]
    question["Question"] --> near["Passages near it"]
    map --> near
    near -->|"the model chooses, and judges each choice"| chosen["Passages that the question turns on"]
    chosen --> phrases["Phrases that they rest on"]
    phrases -->|"where you ask: numbers such as (7.36), the text around, the nearest passages"| near
    chosen --> path["The path from the foundations to the question"]
```

- Code finds every quote again in its source, letter for letter. What is not there is thrown away.
- The model judges every passage that it sees, and gets the next ones when none fits. After two batches without a fitting one the search for that phrase ends.
- A phrase that no passage explains stays in the graph, marked as not found. So you see where your sources end.
- A question brings the passages that it turns on, each with the phrases that it rests on. The graph then grows where you want more: go to a phrase and press →, or ask a question of your own. A search can also follow the phrases by itself, `epistegraph set most_calls 30` allows it 30 calls to the model. Escape stops it, on the command line Ctrl+C, and what was found until then is kept.
- The figures that fit the question are drawn below the passages, in the colours of the terminal.

## What it reads

- PDF files, also scanned ones, and pictures of pages (PNG, JPEG, TIFF and others)
- Markdown, plain text, LaTeX, and code in any language with the usual indentation
- Word, PowerPoint, Excel, OpenDocument, Pages, Keynote and Numbers files, and CSV tables of up to 5,000 rows
- web pages that you saved, EPUB books, papers in JATS XML, mail and calendar files
- a whole Wikipedia, from the `pages-articles` file of its [dumps](https://dumps.wikimedia.org)

[Docling](https://github.com/docling-project/docling) reads what is not plain text. Older Office files (`.ppt`, `.xls`, and off the Mac also `.doc` and `.rtf`) need LibreOffice. Pictures in a folder are passed over, because most are icons and photos: name them to have them read.

A wiki is read article by article and split into sources of up to 20,000 articles. Enter opens the article on its site. Quantities, fractions and dates that a wiki writes with templates are written out; boxes and notes to authors are left out. Each million passages takes about 5 GB on the disk and, at 140 passages a second, two hours for the vectors, so start with a small one such as Simple English. Another computer can hold it for you, see [below](#a-library-on-another-computer).

A changed file is read again, a moved one keeps its place. In a git repository it leaves out what git ignores.

The passages near a question are sent to the provider of your reading model. So `.env` files, key files, files that hold a private key, and notes with a word like "password" or "secret" in their name are left out. This looks at names only, so a password inside another file is not noticed. `add` says what it left out, and why.

## Computing

`/compute` hands an expression to [SymPy](https://www.sympy.org). You can also write words or LaTeX: then the model writes the expression, you see it as a formula, and nothing is computed until you agree. Integrals and solutions are tested afterwards, and the result says how. Without such a line no test was made.

What is known of a name stands behind `where`, as in `integrate(exp(-a*x**2), (x, -oo, oo)) where a positive`. An expression is never run as Python.

## Where the models run

Three small models find passages, put them in order and look at figures without a caption. The third is only needed while you add sources. Each runs where you like, and `/models` changes it:

- **On this computer.** Epistegraph downloads the model from Hugging Face and runs it with [llama.cpp](https://github.com/ggml-org/llama.cpp). When llama.cpp is not there, one fixed build of it is downloaded too. Every download is compared with a checksum. The model starts when it is needed and ends with Epistegraph.
- **On another computer** that you reach with ssh, without a password. Its server is expected at a port there. When it is a Docker container, Epistegraph can start and stop it.
- **At an address**, for a server that you started yourself or a paid service. It must speak the OpenAI form for embeddings and figures, and the form of `/v1/rerank` for the order. A key for it is only sent over https or to this computer.

```bash
epistegraph models                                  # what each does, where it runs, whether it works
epistegraph models use search here                  # find passages with a model on this computer
epistegraph models use rerank HOST                  # reach the server of that computer with ssh
epistegraph models use search https://... MODEL     # a server at an address
epistegraph models start figures                    # start the container on the other computer
```

A model is tried before the change is kept. Vectors of two models cannot be compared, so a model that finds passages is first compared with some passages of your library. When it is the same model, nothing else happens. When it is another one, the library has to be embedded again. You are asked first, with about how long it takes, and you search with the old model until the new vectors are complete.

The reading model is called through [Pydantic AI](https://github.com/pydantic/pydantic-ai) and is always named by you, there is no default. Any provider that Pydantic AI knows will do, also a server on your own computer: `/login`, then `ollama` or `vllm`, asks for its address, and `/model` then lists the models that it has. Small models work, but they choose less well. Give the server a context of about 32,000 tokens. With less, Epistegraph notices and asks with fewer and shorter passages, so it finds less. A key or an address can also come from the variable of its provider, such as `OPENAI_API_KEY` or `OLLAMA_BASE_URL`. Keys and sign-ins that you keep are in `~/.config/epistegraph/auth.json`, which only you can read. With a key each call costs money, and `ask` prints the tokens of every call. A Claude plan [may be used](https://code.claude.com/docs/en/legal-and-compliance) this way for yourself, not for a product for others. OpenAI [allows](https://developers.openai.com/siwc/token-sharing-open-source) its sign-in in open-source apps that run on your own computer.

## A library on another computer

Your sources can live on a computer that you reach with ssh, such as a home server. It reads the files, keeps them and searches in them, and only the passages that were found are sent to yours. You use it from your own computer:

```bash
epistegraph set library_on HOST            # its name, as ssh knows it
epistegraph add --there ~/books            # sends the files, reads and keeps them there
epistegraph set add_to there               # from now on new files go there without --there
```

The first time, you are asked whether Epistegraph may be put there, for which it needs [uv](https://docs.astral.sh/uv/), and Docling when the files need it. Later the Epistegraph there always follows yours. That computer runs macOS or Linux, and its own settings say which models it uses: `epistegraph there models` shows them.

- Only what is new or changed is sent. What sounds like a key or holds a private one stays on your computer, by the same rules as [here](#what-it-reads).
- The reading goes on there when your computer sleeps or the connection is lost, and `epistegraph add` shows it again. Ctrl+C stops it.
- `epistegraph add` without a file looks for changes in the folders of both places. A file stays where it was added first, unless you say `--there` or `--here`.
- A question is asked in both places, and `/library` limits it. Enter opens the file on your computer. When it is not there any more, the copy is fetched into `fetched` in the home folder.
- `epistegraph remove` takes a source out there and deletes the copy. Your file stays.
- `epistegraph there COMMAND` runs any other command on that computer. So a file that is there already, such as the export of a wiki, is added with `epistegraph there add FILE`.

Both must find passages with the same model. The connection is that of ssh, and no port is opened. When the computer is off, your own sources are searched alone, and the search says so. When its graphics card is full, PDF files are read with the processor, about one page in a second.

## Finding your way in the code

```bash
git clone https://github.com/lprsrts/epistegraph
cd epistegraph
uv tool install --editable .
```

The command then runs the code of this folder. Run the last line again with `--reinstall` when `pyproject.toml` names a new package.

The folders follow a question on its way:

```text
src/epistegraph/
  sources/   from a file to passages
    intake.py      takes files in, keeps the map up to date, takes them out again
    readers/       one program for each kind of file
    source.py      splits a text into passages and writes the map
    map.py         finds the passages near a question
    far.py         the same in the library of another computer
    sending.py     reads files into that library, from both sides
    copies.py      the files that were sent there
    there.py       puts Epistegraph on that computer
    figures.py     the same for figures
    libraries.py   choices of sources with a name
    link.py        opens a file at the page of a passage
    cuttings.py    cuts passages out of a PDF file as they are printed
  search/    from a question back to what it rests on
    backward.py    the search, with every prompt it uses
    trail.py       keeps searches, reasoning and what you know
    removal.py     takes something out of them, and brings it back
    tree.py        everything you asked and found as one tree, and the way through it
    desk.py        what the screen and the commands both do with a search
    compute.py     SymPy, behind a list of allowed names
  models/    what each model is for, where it runs, how it is asked
    jobs.py        the jobs, the models that can do them, and the way to each
    reading.py     the one place where a prompt is sent to the reading model
    manage.py      what `/models` does
    providers.py   the providers and their models, as Pydantic AI knows them
    setup.py       what the first start offers
  screen/    what `epistegraph tui` shows
    tui.py         the screen and its keys
    column.py      the texts of the tree in one column, and how one moves in them
    overview.py    the whole tree at once
    reader.py      a passage as it stands on the screen
    commands.py    the slash commands and their lists
    originals.py   passages as they are printed
    looks.py       the themes, and which colour means what
  cli.py     the commands of the terminal
  store.py   the tables with your searches
```

Start with `search/backward.py`. It is the idea of the whole program, and the rest serves it.

A few words mean one thing everywhere, in the code too: a **source** is one file that was read, a **passage** one paragraph of its author, the **map** all passages with their vectors, a **phrase** a few words that name something a passage uses without giving it, and the **path** the passages of a search in the order to read them.

## What it cannot do

- The model can choose a wrong passage or miss one that is there. Two searches for the same question can differ.
- It looks for phrases in English and German only.
- Audio, video and notebooks are not read yet. The LaTeX in Markdown, Office files, web pages and wikis is shown as it is written.
- Slides, documents and web pages open at their start, with the number of the slide or part beside it. Their pictures are not looked at.
- Displayed formulas in scans are left out, because they come out wrong, and in some books they are drawings without a text. The printed passage shows them, and its text has […] in their place, so the model does not see what they say. `add --formulas` reads those that the reader finds, at more than a minute a page.
- After an update that splits sources into passages in a better way, `epistegraph build` says so, and `epistegraph build --again` does it for the sources that are there. No file is read again for that.
- It is used on macOS. On Linux it has read, kept and searched a Wikipedia, but the screen was not used there yet. It is written for Windows too, but was not run there. Windows has no terminal that shows the printed passages. On a Mac with an Intel processor, install llama.cpp yourself.

## Settings and data

`epistegraph status` shows every setting and where it comes from, `epistegraph set NAME VALUE` keeps one. An environment variable wins over a kept value.

| Name | Variable | Default | Meaning |
| --- | --- | --- | --- |
| `home` | `EPISTEGRAPH_HOME` | `~/.local/share/epistegraph` | the folder with all data |
| `embed_on` | `EPISTEGRAPH_EMBED_ON` | what `embed_ssh` says | where the model that finds passages runs: `here`, `direct` for its address, or a host for ssh |
| `embed_file` | `EPISTEGRAPH_EMBED_FILE` | `qwen3-embedding-0.6b` | the model that runs here, by its name or as a GGUF file |
| `embed_url` | `EPISTEGRAPH_EMBED_URL` | `http://127.0.0.1:8090/v1/embeddings` | its server, when it does not run here |
| `embed_ssh` | `EPISTEGRAPH_EMBED_SSH` | not set | the host for every model that has no place of its own |
| `embed_model` | `EPISTEGRAPH_EMBED_MODEL` | `qwen3-embedding-4k` | its name on the server. Change it with `models use`, because the library has to fit it |
| `rerank_on`, `_file`, `_url`, `_model` | `EPISTEGRAPH_RERANK_ON`, ... | port 8091, `qwen3-reranker-0.6b` | the same for the model that puts passages in order |
| `vision_on`, `_file`, `_url`, `_model` | `EPISTEGRAPH_VISION_ON`, ... | port 8092, `qwen3-vl-4b` | the same for the model that looks at figures |
| `read_model` | `EPISTEGRAPH_READ_MODEL` | not set: no question is answered | the model that searches, as `provider:model` |
| `most_calls` | `EPISTEGRAPH_MOST_CALLS` | not set: a question is one step | with a number, a search follows the phrases by itself and asks the model that often at the most. `endless` goes on until your sources have nothing new, which can take hours |
| `theme` | `EPISTEGRAPH_THEME` | `auto` | the look of the screen, by its name in `/theme`. `auto` takes one of the next two |
| `theme_dark` | `EPISTEGRAPH_THEME_DARK` | `terminal` | the look when the terminal is dark |
| `theme_light` | `EPISTEGRAPH_THEME_LIGHT` | `terminal` | the look when the terminal is light |
| `library_on` | `EPISTEGRAPH_LIBRARY_ON` | not set | the computer with a further library, by its name for ssh |
| `add_to` | `EPISTEGRAPH_ADD_TO` | `here` | where new files are read and kept: `here`, or `there` on the computer of `library_on` |
| `reader` | `EPISTEGRAPH_READER` | the one in `docling/venv` in the home folder | the Python of the environment with Docling |

The settings file and the kept keys and sign-ins are not in the home folder. They are `epistegraph/settings.json` and `epistegraph/auth.json` under `XDG_CONFIG_HOME`, by default under `~/.config`.

Everything else is in the home folder: the text of your sources, the map, the searches in `state.sqlite`, and the models. Your files stay where they are and are never changed.

## License

[MIT](https://github.com/lprsrts/epistegraph/blob/main/LICENSE).
