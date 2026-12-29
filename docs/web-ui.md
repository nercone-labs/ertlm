# Web interface

`ertlm serve MODEL` serves a page to chat with the model at its address,
<http://127.0.0.1:8080/> by default. `--no-ui` leaves it out.

- Answers appear as they are written, with Markdown, tables and coloured code. Reasoning is folded
  away above the answer. HTML and SVG that a model writes can be looked at (the eye above the code).
- Below each message are the numbers the server gives: tokens, time and speed of reading and of generating,
  how much of the prompt was still known (`cached`), and how many guessed tokens were right.
  The ring beside the model's name shows how full its context is, and the cube at the left tells about
  the model and all requests since the server started.
- Edit a message or ask for an answer again, and the chat branches: the arrows below lead from one version
  to the other. Only the bin deletes. A chat can also go on as a new one from any message.
- `+` sets how much the model should think, adds text files (also by dropping or pasting them) and
  sets a system message.
- The settings have the theme, an API key for servers that ask for one, and sampling values. What is left
  empty there is as the server has it.

Enter sends a message and Shift+Enter begins a new line; ⌘K or Ctrl+K searches the chats.

## What is kept, and where

Chats and settings stay in the browser (IndexedDB and local storage), the API key among them.
The server keeps no chats, only the state of the last few prompts in memory
([Serving](cli.md#serving)). *Settings, Data* writes all chats to a file, reads one, or
deletes them. Browsers keep them for an address: `localhost:8080` and `127.0.0.1:8080` have chats of
their own, and another program at the same address could read them. Some browsers delete what was not
used for weeks.

A chat can be open in several tabs at once. What one changes shows in the others, and of two changes to the same thing the later
one stays. An answer is kept while it is written, every few seconds.

The page loads nothing from other servers: no fonts, scripts or statistics. Pictures in
answers are shown as links, because loading them would tell their servers what you read. Pages that a
model wrote run in a sandbox when you look at them: they reach neither your chats nor this server, and the
browser is told to let them load and send nothing. (One that never ends can still make its tab stand still.)

Only text files can be attached, as the models that ErtLM runs read only text. Formulas are shown as they are
written.
