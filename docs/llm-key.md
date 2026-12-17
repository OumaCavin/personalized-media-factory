# The language model key

One key, and it is used in two places: the agent and the judge of Module 2,
and the judge of the batch run of Module 3. Everything the agent does is a
call to a language model, and the judge is a language model that reads an
image, so a run without a key has no verdicts in it.

Nothing in this document puts a key into a file that is committed, and
nothing puts a key into a shell history.

## Where the key comes from

The key is a **Token Factory** API key. The course sends two promo codes
and they pay for different things: the **AI Cloud** code pays for GPU Jobs
and Endpoints, and the **Token Factory** code pays for language model
calls. If you redeemed only one of them, the judge is the one that needs
the other [1].

1. Sign in at <https://tokenfactory.nebius.com/>.
2. Open the **API keys** section of your project.
3. **Create API key**, give it a name you will recognise later, and
   **Create**.
4. **Copy the key the moment it is shown.** Token Factory never shows it
   again, and there is no page that can fetch it later.

The key is used as a bearer token: `Authorization: Bearer $NEBIUS_API_KEY`.

**Any OpenAI-compatible endpoint works.** The repository is not tied to
Nebius: the base URL, the key and the model all come from the environment.

| Variable | What it is |
| --- | --- |
| `MEDIAGEN_LLM_API_KEY`, or `NEBIUS_API_KEY` | the key of the endpoint |
| `MEDIAGEN_LLM_BASE_URL` | the endpoint, `https://api.tokenfactory.nebius.com/v1/` by default |
| `MEDIAGEN_LLM_MODEL` | the model the agent runs on, `zai-org/GLM-5.3-Flash` by default |

The judge needs a model that can **see** an image, because it reads the
image and answers with a verdict, the problems and a fix for the prompt.
A text-only model cannot do that.

## Where the key lives on a shared cluster

A key typed inline is a key in `~/.bash_history`, on a machine other people
have accounts on, and it is on the screen while you type it. So on the
cluster the key lives in one file, outside the checkout, readable only by
you:

```bash
# once, on the login node
mkdir -p ~/scratch/mediafactory/secrets
cat > ~/scratch/mediafactory/secrets/token_factory_key
# paste the key, then press Ctrl+D
chmod 600 ~/scratch/mediafactory/secrets/token_factory_key
```

`cat` writes exactly what you paste, with no indentation and no editor
between you and the file. If you would rather use an editor, `nano` works
the same way: paste, **Ctrl+O** to write, Enter to confirm, **Ctrl+X** to
exit. The one thing an editor can do wrong is indent, so check afterwards.

The file needs no extension. A text file holds one line of characters and
nothing reads a format out of its name; the rule that a PNG has to end in
`.png` is about image writers, not about this.

Then the key goes into the environment of the shell that needs it:

```bash
export MEDIAGEN_LLM_API_KEY="$(cat ~/scratch/mediafactory/secrets/token_factory_key)"
```

The command substitution strips the newline at the end of the file, so the
variable holds the key and nothing else. `export` lasts for that shell
only, so a new shell needs the line again.

## Checking the key

Three checks, and none of them prints the key:

```bash
# 1. no leading space: an editor that indented would break the token
grep -c '^[[:space:]]' ~/scratch/mediafactory/secrets/token_factory_key   # 0 is right

# 2. the length of the key
wc -c < ~/scratch/mediafactory/secrets/token_factory_key

# 3. does it authenticate, and can the project see the judge's model?
#    this listing is free, it costs no tokens
curl -sS https://api.tokenfactory.nebius.com/v1/models -H "Authorization: Bearer ${MEDIAGEN_LLM_API_KEY}" | python -c "import json,sys; d=json.load(sys.stdin)['data']; print(len(d),'models'); print([m['id'] for m in d][:12])"
```

The command is on one line on purpose. A command split over several lines
with a backslash at the end of each one breaks the moment a blank line
follows the backslash, and then the first line runs on its own — without
the header, which is how an API answers `token is not present` while the
key is perfectly good.

If `zai-org/GLM-5.3-Flash` is in that list, the judge runs as it is. If it
is not, pick any vision model from the list and give it to the command
with `--judge-model`.

The key itself can be checked without printing it:

```bash
[ -n "${MEDIAGEN_LLM_API_KEY}" ] && echo "the key is set, ${#MEDIAGEN_LLM_API_KEY} characters" || echo "the key is missing from this shell"
```

## What the key is used for

| Command | Where it runs | What it needs the key for |
| --- | --- | --- |
| `mediagen agent` | anywhere | the agent and the judge of the Module 2 questions |
| `mediagen showcase` | anywhere | the verdict on our own card, for the post |
| `mediagen factory judge` | **the login node** | the verdicts of the run's assets |

The judge of the factory runs on the login node and not on a compute node,
because the compute nodes of the cluster have no route out to the internet.
That is also why the worker reads the verdicts from a file instead of
asking for them: the run writes the assets, the judge writes the verdicts
next to them, and the worker reads them between records.

## When the module is done

```bash
rm -f ~/scratch/mediafactory/secrets/token_factory_key
```

The key is a password that authorises paid inference. If it is ever pasted
into a chat, a commit, a log or a screenshot, revoke it in the API keys
section of Token Factory and create a new one: the same rule applies to the
GitHub token that was once in the remote URL of a clone.

## References

1. DataTalks.Club, Nebius credits guide for this course: <https://datatalksclub.github.io/docs/courses/production-ai-agents-generative-media/nebius-credits/>
2. Nebius Token Factory, Quickstart: <https://docs.tokenfactory.nebius.com/quickstart>
