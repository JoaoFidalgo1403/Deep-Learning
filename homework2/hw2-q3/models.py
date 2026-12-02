import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence as pack
from torch.nn.utils.rnn import pad_packed_sequence as unpack


def reshape_state(state):
    h_state = state[0]
    c_state = state[1]
    new_h_state = torch.cat([h_state[:-1], h_state[1:]], dim=2)
    new_c_state = torch.cat([c_state[:-1], c_state[1:]], dim=2)
    return (new_h_state, new_c_state)


class BahdanauAttention(nn.Module):
    """
    Bahdanau attention mechanism:
    score(h_i, s_j) = v^T * tanh(W_h h_i + W_s s_j)
    """

    def __init__(self, hidden_size):
        super(BahdanauAttention, self).__init__()
        self.W_s = nn.Linear(hidden_size, hidden_size)  
        self.W_h = nn.Linear(hidden_size, hidden_size)  
        self.v = nn.Linear(hidden_size, 1)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh()
        )

        
    def forward(self, query, encoder_outputs, src_lengths):
        """
        query:          (batch_size, max_tgt_len, hidden_size)
        encoder_outputs:(batch_size, max_src_len, hidden_size)
        src_lengths:    (batch_size)
        Returns:
            attn_out:   (batch_size, max_tgt_len, hidden_size) - attended vector
        """
        mask = self.sequence_mask(src_lengths)

        scores = self.v(torch.tanh(self.W_s(query) + self.W_h(encoder_outputs))) 
        scores = scores.squeeze(-1).unsqueeze(1) 

        scores = scores.masked_fill(mask.unsqueeze(1) == 0, float('-inf'))  

        alignment = torch.softmax(scores, dim=-1) 

        context = torch.bmm(alignment, encoder_outputs) 
        
        attn_h_t = self.mlp(torch.cat([context, query], dim=2))

        return attn_h_t, alignment
        
    def sequence_mask(self, lengths):
        """
        Creates a boolean mask from sequence lengths.
        True for valid positions, False for padding.
        """
        batch_size = lengths.numel()
        max_len = lengths.max()
        return (torch.arange(max_len, device=lengths.device)
                .unsqueeze(0)
                .repeat(batch_size, 1)
                .lt(lengths.unsqueeze(1)))


class Encoder(nn.Module):
    def __init__(
        self,
        src_vocab_size,
        hidden_size,
        padding_idx,
        dropout,
    ):
        super(Encoder, self).__init__()
        self.hidden_size = hidden_size // 2
        self.dropout = dropout

        self.embedding = nn.Embedding(
            src_vocab_size,
            hidden_size,
            padding_idx=padding_idx,
        )
        self.lstm = nn.LSTM(
            hidden_size,
            self.hidden_size,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(self.dropout)

    def forward(
        self,
        src,
        lengths,
    ):
        # src: (batch_size, max_src_len)
        # lengths: (batch_size)
        #############################################
        # TODO: Implement the forward pass of the encoder
        # Hints:
        # - Use torch.nn.utils.rnn.pack_padded_sequence to pack the padded sequences
        #   (before passing them to the LSTM)
        # - Use torch.nn.utils.rnn.pad_packed_sequence to unpack the packed sequences
        #   (after passing them to the LSTM)
        #############################################
        emb = self.embedding(src)  # (batch, src_len, embed_dim)
        emb = self.dropout(emb)  # Apply dropout to embeddings

        lengths = lengths.to('cpu').to(torch.int64)

        packed_emb = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_output, final_hidden = self.lstm(packed_emb)
        enc_output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        enc_output = self.dropout(enc_output)  # Apply dropout to outputs
        final_hidden = self._reshape_hidden(final_hidden)
        return enc_output, final_hidden
        #############################################
        # END OF YOUR CODE
        #############################################
        # enc_output: (batch_size, max_src_len, hidden_size)
        # final_hidden: tuple with 2 tensors
        # each tensor is (num_layers * num_directions, batch_size, hidden_size)

    def _merge_tensor(self, state_tensor):
        forward_states = state_tensor[::2]  # Extract forward states
        backward_states = state_tensor[1::2]  # Extract backward states
        return torch.cat([forward_states, backward_states], dim=2) # Concatenate

    def _reshape_hidden(self, hidden):
        """
        hidden:
            num_layers * num_directions x batch x hidden_dim // 2
            or a tuple of these
        returns:
            num_layers x batch x hidden_dim
        """
        if isinstance(hidden, tuple): 
            return tuple(self._merge_tensor(h) for h in hidden)
        else: 
            return self._merge_tensor(hidden)


class Decoder(nn.Module):
    def __init__(
        self,
        hidden_size,
        tgt_vocab_size,
        attn,
        padding_idx,
        dropout,
    ):
        super(Decoder, self).__init__()
        self.hidden_size = hidden_size
        self.tgt_vocab_size = tgt_vocab_size
        self.dropout = dropout

        self.embedding = nn.Embedding(
            self.tgt_vocab_size, self.hidden_size, padding_idx=padding_idx
        )

        self.dropout = nn.Dropout(self.dropout)
        self.lstm = nn.LSTM(
            self.hidden_size,
            self.hidden_size,
            batch_first=True,
        )

        self.attn = attn

        self.Wout = nn.Linear(self.hidden_size * 2, self.hidden_size)

    def forward(
        self,
        tgt,
        dec_state,
        encoder_outputs,
        src_lengths,
    ):
        # tgt: (batch_size, max_tgt_len)
        # dec_state: tuple with 2 tensors
        # each tensor is (num_layers * num_directions, batch_size, hidden_size)
        # encoder_outputs: (batch_size, max_src_len, hidden_size)
        # src_lengths: (batch_size)
        # bidirectional encoder outputs are concatenated, so we may need to
        # reshape the decoder states to be of size (num_layers, batch_size, 2*hidden_size)
        # if they are of size (num_layers*num_directions, batch_size, hidden_size)
        if dec_state[0].shape[0] == 2:
            dec_state = reshape_state(dec_state)
        
        #############################################
        # TODO: Implement the forward pass of the decoder
        # Hints:
        # - the input to the decoder is the previous target token,
        #   and the output is the next target token
        # - New token representations should be generated one at a time, given
        #   the previous token representation and the previous decoder state
        # - Add this somewhere in the decoder loop when you implement the attention mechanism in 3.2:
        # if self.attn is not None:
        #     output = self.attn(
        #         output,
        #         encoder_outputs,
        #         src_lengths,
        #     )
        #############################################
        tgt_len = tgt.size(1)

        emb = self.embedding(tgt)  # Get embeddings for the token
        emb = self.dropout(emb)  # Apply dropout to embeddings

        output_tokens = []

        for t in range(tgt_len):
            emb_tgt_token = emb[:, t, :]
            emb_tgt_token = emb_tgt_token.unsqueeze(1)

            # Pass embeddings through the LSTM
            output, dec_state = self.lstm(emb_tgt_token, dec_state)
            
            # Apply attention if available
            if self.attn is not None:
                output, _ = self.attn(output, encoder_outputs, src_lengths)

            output = self.dropout(output) # Apply dropout to output
            output_tokens.append(output)
            
        # Stack outputs (batch_size, max_tgt_len, vocab_size)
        outputs = torch.cat(output_tokens, dim=1)

        if outputs.size(1) > 1:
            outputs = outputs[:, :-1, :]

        return outputs, dec_state
        #############################################
        # END OF YOUR CODE
        #############################################
        # outputs: (batch_size, max_tgt_len, hidden_size)
        # dec_state: tuple with 2 tensors
        # each tensor is (num_layers, batch_size, hidden_size)


class Seq2Seq(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
    ):
        super(Seq2Seq, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.generator = nn.Linear(decoder.hidden_size, decoder.tgt_vocab_size)

        self.generator.weight = self.decoder.embedding.weight

    def forward(
        self,
        src,
        src_lengths,
        tgt,
        dec_hidden=None,
    ):

        encoder_outputs, final_enc_state = self.encoder(src, src_lengths)

        if dec_hidden is None:
            dec_hidden = final_enc_state

        output, dec_hidden = self.decoder(
            tgt, dec_hidden, encoder_outputs, src_lengths
        )

        return self.generator(output), dec_hidden
