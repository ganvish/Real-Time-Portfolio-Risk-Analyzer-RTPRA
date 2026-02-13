import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.0):
        super(LSTMAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_dim, # Input to decoder is the hidden state (or projected)
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Output layer to reconstruct input
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        
        # Encode
        # enc_out shape: (batch_size, seq_len, hidden_dim)
        # hidden/cell shape: (num_layers, batch_size, hidden_dim)
        enc_out, (hidden, cell) = self.encoder(x)
        
        # Use the last hidden state as the context vector
        # We need to replicate it for each time step for the decoder 
        # OR we can treat it as a sequence to sequence with the hidden state passed
        
        # Simplest reconstruction approach: 
        # Pass the encoder output sequence to decoder (reconstruction) 
        # But true autoencoder usually compresses to a bottleneck.
        
        # Let's use the sequence-to-sequence autoencoder approach where we reconstruct the sequence.
        # We'll use the encoder outputs as input to the decoder to reconstruct.
        # Ideally, we compress it.
        
        # Let's try to reconstruct x from the compressed hidden state.
        # Repeat the last hidden state to match sequence length
        # hidden[-1] is the last layer's hidden state: (batch_size, hidden_dim)
        
        last_hidden = hidden[-1] 
        # Repeat: (batch_size, seq_len, hidden_dim)
        seq_len = x.size(1)
        repeated_hidden = last_hidden.unsqueeze(1).repeat(1, seq_len, 1)
        
        # Decode
        dec_out, _ = self.decoder(repeated_hidden)
        
        # Project back to input dim
        reconstructed = self.output_layer(dec_out)
        
        return reconstructed
