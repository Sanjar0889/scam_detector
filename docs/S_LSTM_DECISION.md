# S-LSTM architecture decision

## Evidence from the supplied documents

Neither supplied PDF defines **S-LSTM**. The course guideline requires multiple comparable experiments but names no specific recurrent architecture. The KURISUTINA week-one plan says only “a small CNN or LSTM in PyTorch”; it does not mention S-LSTM, a paper, equations, or a reference implementation.

Therefore, `S-LSTM` is ambiguous. It could mean stacked LSTM, state LSTM, structural LSTM, or Sentence-State LSTM. Silently using `torch.nn.LSTM` would not satisfy the user's explicit requirement that S-LSTM must not be replaced by an ordinary LSTM.

## Implemented interpretation

Experiment 5 implements a compact **Sentence-State LSTM**. It has:

- one recurrent state per word;
- one global sentence state;
- word-to-left-neighbour, word-to-self, word-to-right-neighbour, and sentence-to-word gated memory flow;
- word-to-sentence and sentence-to-self gated memory flow;
- a configurable number of parallel state-transition steps;
- masked pooling plus the final sentence state for binary classification.

The implementation is in `src/divergence_meter/models/neural.py`. It is not an ordinary sequential LSTM and does not call `torch.nn.LSTM`.

This is a documented project decision, not a claim that the PDF required Sentence-State LSTM. If the lecturer or team later supplies another definition, replace only `SentenceStateLSTM` and keep the training, evaluation, artifact, and inference interfaces unchanged.
