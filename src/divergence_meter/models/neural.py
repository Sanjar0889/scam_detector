from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SparseFeatureMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(previous, hidden), nn.ReLU(), nn.Dropout(dropout)))
            previous = hidden
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)


class CharacterCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        channels: int,
        kernel_sizes: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList([nn.Conv1d(embedding_dim, channels, kernel) for kernel in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernel_sizes), 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        embedded = self.embedding(tokens).transpose(1, 2)
        pooled = [F.adaptive_max_pool1d(F.relu(convolution(embedded)), 1).squeeze(2) for convolution in self.convolutions]
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)


class SentenceStateLSTM(nn.Module):
    """A compact Sentence-State LSTM with word nodes and one global sentence node.

    This is intentionally not an ordinary sequential LSTM. Word states exchange
    information with left/right neighbours and the global sentence state for a
    fixed number of recurrent state-transition steps.
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, state_steps: int, dropout: float) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_steps = state_steps
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.input_projection = nn.Linear(embedding_dim, hidden_dim)
        self.word_gates = nn.Linear(hidden_dim * 5, hidden_dim * 6)
        self.word_candidate = nn.Linear(hidden_dim * 4, hidden_dim)
        self.sentence_word_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.sentence_self_gate = nn.Linear(hidden_dim, hidden_dim)
        self.sentence_output_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    @staticmethod
    def _shift_left(states: torch.Tensor) -> torch.Tensor:
        return F.pad(states[:, :-1], (0, 0, 1, 0))

    @staticmethod
    def _shift_right(states: torch.Tensor) -> torch.Tensor:
        return F.pad(states[:, 1:], (0, 0, 0, 1))

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        mask = tokens.ne(0).unsqueeze(-1)
        mask_float = mask.float()
        embedded = self.embedding(tokens)
        word_h = torch.tanh(self.input_projection(embedded)) * mask_float
        word_c = torch.zeros_like(word_h)
        denominator = mask_float.sum(dim=1).clamp_min(1.0)
        sentence_h = word_h.sum(dim=1) / denominator
        sentence_c = torch.zeros_like(sentence_h)

        for _ in range(self.state_steps):
            left_h, right_h = self._shift_left(word_h), self._shift_right(word_h)
            left_c, right_c = self._shift_left(word_c), self._shift_right(word_c)
            expanded_sentence_h = sentence_h.unsqueeze(1).expand_as(word_h)
            expanded_sentence_c = sentence_c.unsqueeze(1).expand_as(word_c)
            gate_input = torch.cat((left_h, word_h, right_h, expanded_sentence_h, torch.tanh(self.input_projection(embedded))), dim=-1)
            input_gate, output_gate, left_gate, self_gate, right_gate, sentence_gate = self.word_gates(gate_input).chunk(6, dim=-1)
            input_gate, output_gate = torch.sigmoid(input_gate), torch.sigmoid(output_gate)
            left_gate, self_gate, right_gate, sentence_gate = (torch.sigmoid(gate) for gate in (left_gate, self_gate, right_gate, sentence_gate))
            candidate = torch.tanh(self.word_candidate(torch.cat((left_h, word_h, right_h, torch.tanh(self.input_projection(embedded))), dim=-1)))
            new_word_c = left_gate * left_c + self_gate * word_c + right_gate * right_c + sentence_gate * expanded_sentence_c + input_gate * candidate
            new_word_h = output_gate * torch.tanh(new_word_c)
            word_c = new_word_c * mask_float
            word_h = new_word_h * mask_float

            sentence_expanded = sentence_h.unsqueeze(1).expand_as(word_h)
            word_to_sentence = torch.sigmoid(self.sentence_word_gate(torch.cat((word_h, sentence_expanded), dim=-1))) * mask_float
            sentence_self = torch.sigmoid(self.sentence_self_gate(sentence_h))
            aggregated = (word_to_sentence * word_c).sum(dim=1) / denominator
            sentence_c = sentence_self * sentence_c + aggregated
            pooled_h = word_h.sum(dim=1) / denominator
            sentence_output = torch.sigmoid(self.sentence_output_gate(torch.cat((sentence_h, pooled_h), dim=-1)))
            sentence_h = sentence_output * torch.tanh(sentence_c)

        pooled = word_h.sum(dim=1) / denominator
        representation = self.dropout(torch.cat((pooled, sentence_h), dim=-1))
        return self.classifier(representation).squeeze(1)
