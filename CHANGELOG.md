# Changes

## 1.0.1

- An answer from the model that breaks off part way raises `ProviderError`, like any other lost connection. Before, Python's own `IncompleteRead` came through.

## 1.0.0

- The first release on PyPI: `pip install greyhound-insights`.
- Asking for one day works with version 2 of the data client.
- A long answer from the API is shortened at a whole row or field. It used to be cut in the middle, which left the model with broken data.
- With Claude, a long question that used up its calls ended in an error. It now ends in an answer.
- Works with newer models that take no temperature, or that name the token limit another way.
- The free key's reach is described as it is now: yesterday's racing.
