# Shared experiment code

A gateway client written for the experiment scripts. No script in this repository imports it:
`arc_validation_deepseek.py` looks for it at another path and stops. Nothing here produces a result of
its own, and nothing here should be cited as evidence.

| File | What it does |
|------|--------------|
| `eden_gateway.py` | an OpenAI-compatible client wrapper for pointing an experiment at a shared gateway rather than at a provider directly. Standard library only, so it can be imported from any experiment directory without adding a dependency. |

## Configuration

The adapter reads two environment variables:

- `EDEN_GATEWAY_URL`
- `EDEN_GATEWAY_API_KEY`

The experiments' runners read each provider's own key instead, as their `REPRODUCE.md` files
say. Neither variable is required to read this repository or to re-analyse
the results already recorded in it.
