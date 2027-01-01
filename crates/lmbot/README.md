# LMBot

LMBot is a native Rust desktop app for the model running in LLM Maxxer. Its egui interface shares Maxxer's Markdown parser and fonts, with its own light and dark themes. Local tasks need no API key, browser, Python or Node runtime. Optional tools connect a Chromium browser, GitHub, GitLab and GitHub Codespaces.

LMBot is released under the [Unlicense](https://github.com/reterret/llm-maxxer/blob/main/LICENSE). Third-party dependencies retain their own licenses.

## Start

On Windows, extract the [release archive](https://github.com/reterret/llm-maxxer/releases/tag/lmbot-v0.1.0) and keep the three programs together. Models are separate. To build from source, run `cargo build --release --locked --workspace` from the repository root.

- **Desktop** — Load a model in LLM Maxxer, open **API server**, use host `127.0.0.1`, click **Start Server**, then **Open LMBot**. Keep the executables in the same directory.
- **Existing server** — Open `target/release/lmbot.exe` on Windows or run `./target/release/lmbot` on Linux. Click **LLM Maxxer** at lower left to change the port, reconnect or switch between light and dark.
- **Command line** — Start `llm-maxxer serve -m path/to/model.gguf --host 127.0.0.1 --port 8080`, then launch `lmbot --port 8080` in another terminal. Use either the desktop server or the CLI server. Only one process needs to load the model.

LMBot checks `/health` and `/v1/models` on IPv4 loopback and streams from `/v1/chat/completions`. Both servers serve one generation at a time. Other tasks wait in the queue. Stop cancels the selected request, and closing LMBot leaves unfinished turns available for manual retry.

## Try a task

1. Choose **Atlas** and use the **+** beside the message box to import a small text document. The app copies the file into **Files** and adds a reference to your draft.
2. Ask “Summarize this file in five bullets. Ask Scout to check for missing information, then propose a new summary.md.” Press Enter to send. Shift + Enter adds a line break.
3. Review the activity in the thread. When a proposal appears, check the filename and contents, then approve or decline. A **Created** entry confirms a successful write. The save icon under any reply also lets you save that reply as Markdown.
4. Open the conversation title at the top to switch conversations, start a new one, delete one or hand off the next turn to another bot. The pencil icon or Ctrl+N starts a new task. Create a bot with the **+** at the top of the sidebar. Click a bot's name in the header to set its standing instructions and notes.

The monitor icon shows or hides the bot's desk: what it is doing now, its routines, shared files and enabled plugins. It needs a window at least 1020 points wide.

**Routines** run at minute intervals while both apps are running. Saving a routine starts its timer. **Run now** starts a separate task immediately. An overdue routine runs once on reconnect, skipping missed intervals. Each run has tools enabled and still requires approval for file creation. No routine is enabled by default.

## Plugins

Open **Plugins**, enable a service, and select **Try in chat** to prepare a draft. You can also start a task with a shortcut from the table. Shortcuts request the first action directly, then the model receives the result and can propose follow-up actions. Leave **Tools on**.

| Shortcut | What it does |
| --- | --- |
| `/browse https://example.org Summarize the page.` | Opens the site in a fresh headless profile. The bot can read accessible text, fill text fields and click links and buttons in the same turn. |
| `/github reterret/llm-maxxer commits` | Reads recent commits. Choose `issues` or `pulls` for the other views. |
| `/gitlab gitlab-org/gitlab issues` | Reads issues on GitLab.com. Also supports `pulls` for merge requests and `commits`. Use one group and project. |
| `/spaces` | Lists your GitHub Codespaces and their states. |
| `/provision owner/repo main` | Requests a new Codespace from a branch. Use a trusted repository. |
| `/cloud NAME status` | Checks Git status in the named Codespace. Other jobs are `files`, `check`, `test` and `stop`. |

All plugins start disabled. **Allow once** approves the displayed action. **Decline** ends the turn. Requests expire after ten minutes. A routine waits for the same approval. Changing a plugin affects future turns. Stop a running task separately.

- **Browser** uses Chrome, Edge or Chromium. Set `LMBOT_BROWSER` to the absolute executable path for a nonstandard install. LMBot uses the [Chrome DevTools Protocol](https://developer.chrome.com/blog/remote-debugging-port) with a temporary profile. It does not reuse signed-in tabs. Downloads are disabled. Pop-ups, file uploads and login flows are unsupported. A page can redirect, make requests or transmit text immediately as it is typed. Check the destination and never enter secrets.
- **Accounts** use the installed [GitHub CLI](https://cli.github.com/) or [GitLab CLI](https://docs.gitlab.com/cli/api/) on PATH. Sign in outside LMBot with `gh auth login` or `glab auth login`. The active account supplies the permissions. Account views use read-only requests. The app sends selected results to your local model.
- **Cloud computers** use GitHub CLI with Codespaces permissions. If necessary, authorize the scope with `gh auth refresh -h github.com -s codespace`. [Provisioning](https://docs.github.com/en/rest/codespaces/codespaces) uses the default machine and a 30-minute idle timeout. Check `/spaces` for readiness. [Remote jobs](https://cli.github.com/manual/gh_codespace_ssh) require SSH support and run Git or `cargo check --locked` or `cargo test --locked` in the Codespace. The repository needs Rust for Cargo jobs. LMBot does not upload your local workspace or move inference off your computer.

**Cloud costs and permissions** — Creating or resuming a Codespace may incur charges. Repository setup, builds and tests can execute repository code. The client times out after five minutes. Canceling a local request does not undo a remote operation. Use `/cloud NAME stop` to stop compute and manage ongoing storage in [GitHub Codespaces](https://github.com/codespaces). Confirm the actual machine state there before retrying provisioning.

## Local data and limits

- Data lives under `%LOCALAPPDATA%\LMBot` on Windows or `~/.lmbot` elsewhere. Set `LMBOT_HOME` for a different location. Only one instance may use a data folder at a time.
- `state.json` is plain text. It includes conversations, bot instructions, pending files and schedules. Deleting a thread keeps the files. All bots share the same `Files` directory.
- With **Tools on**, a bot can list files, read text in 4,000-character chunks, search the first 100 files for up to 20 matching lines, consult a teammate, and propose new files. Input and output are limited to flat UTF-8 files up to 256 KiB with extensions txt, md, csv, tsv, json, toml, log, rs, yaml or yml. No overwrites. Keep the directory under your control. It does not provide OS-level isolation.
- The agent recognizes structured JSON and a limited XML function syntax from model output. Small models may ignore requests, produce invalid commands or claim actions they did not take. Check the activity and files. **Tools off** disables action dispatch. Each turn allows six actions, up to 1,536 generated tokens per request, and a recent message window of 9,500 bytes before tool results. Use shorter inputs if the model runs out of context.
- Web pages, repository data and model output can contain misleading instructions. Review every action. Approved actions and model replies can appear in the saved task history.
- The [Grok Bot launch description](https://forum.cursor.com/t/introducing-grok-bot/168053) informed the bot, handoff and approval workflows, and xAI's [design article](https://grok.com/news/designing-grok-bot) informed the layout. LMBot runs on the desktop. It exposes a fixed set of cloud jobs and has no mobile client.

## Verify

```sh
cargo test --release -p lmbot
cargo clippy --release -p lmbot --all-targets --no-deps -- -D warnings
# With a tool-capable local Maxxer server on 8080
cargo test --release -p lmbot live_workspace -- --ignored --nocapture
# Optional live checks for Chromium and a signed-in GitHub CLI
cargo test --release -p lmbot browser_roundtrip -- --ignored
cargo test --release -p lmbot github_public_commits -- --ignored
```

The live test uses temporary files and checks that the model can recover a generated project code and propose a file without writing it.
