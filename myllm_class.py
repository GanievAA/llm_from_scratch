import torch
import torch.nn as nn 
from collections import OrderedDict

class DecoderBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.attention_layer = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads, batch_first=True)
        self.dropout = nn.Dropout(p=0.1)
        self.layer_norm1 = nn.LayerNorm(embedding_dim)
        self.feed_forward_layer = nn.Sequential(nn.Linear(embedding_dim, out_features=embedding_dim*4), nn.ReLU(), nn.Linear(embedding_dim*4, embedding_dim))
        self.layer_norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        attn_mask = torch.triu(torch.ones((x.shape[1], x.shape[1]), device=x.device), diagonal=1).to(torch.bool)
        x_attn, _ = self.attention_layer(x, x, x, attn_mask=attn_mask)
        x_attn = self.dropout(x_attn)
        x_add_norm1 = self.layer_norm1(x + x_attn)
        x_ff = self.dropout(self.feed_forward_layer(x_add_norm1))
        x_add_norm2 = self.layer_norm2(x_ff + x_add_norm1)
        return x_add_norm2


class BaseLLM(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, max_text_len=1024, num_heads=8):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.max_text_len = max_text_len
        self.embedding_layer = nn.Embedding(num_embeddings=num_embeddings, embedding_dim=embedding_dim)
        self.positional_embedding_layer = nn.Embedding(num_embeddings=max_text_len, embedding_dim=embedding_dim)
        self.decoder_block1 = DecoderBlock(embedding_dim=embedding_dim, num_heads=num_heads)
        self.decoder_block2 = DecoderBlock(embedding_dim=embedding_dim, num_heads=num_heads)
        self.linear_layer = nn.Linear(in_features=embedding_dim, out_features=num_embeddings)

    def forward(self, x):
        position = torch.arange(x.shape[1], dtype=torch.long, device=x.device)
        x_emb = self.embedding_layer(x)
        pos = self.positional_embedding_layer(position)
        x_pos = x_emb + pos
        x_decoder = self.decoder_block1(x_pos)
        x_decoder = self.decoder_block2(x_decoder)
        x = self.linear_layer(x_decoder)
        return x

    def generate(self, indices, eos_token_id, pad_token_id, max_new_tokens=128, num_beams=3, method='beam_search', temperature=0.5, top_k=10):
        was_in_training_mode = self.training
        batch_size = indices.shape[0]
        prompt_len = indices.shape[1]
        self.eval()
        with torch.no_grad():
            if method == 'beam_search':
                for generated_token_number in range(max_new_tokens):
                    if generated_token_number == 0:
                        values, pred_indices = torch.topk(torch.log_softmax(self.forward(x=indices)[:, -1, :], dim=-1), dim=1, k=num_beams)
                        indices_batch = torch.concat((indices.repeat_interleave(num_beams, dim=0), pred_indices.reshape(-1, 1)), dim=1)
                        values = values.reshape(-1, 1)
                    else:
                        values2, pred_indices2 = torch.topk(torch.log_softmax(self.forward(indices_batch)[:, -1, :], dim=-1), dim=1, k=num_beams)
                        has_eos_token = (indices_batch == eos_token_id).any(dim=1, keepdim=True)
                        eos_score_mask = torch.tensor([[0.0] + [-1e9] * (num_beams-1)], device=indices.device, dtype=values2.dtype)
                        values2 = torch.where(has_eos_token, eos_score_mask, values2)
                        pred_indices2 = torch.where(has_eos_token, pad_token_id, pred_indices2)
                        values, selected_idx = torch.topk((values + values2).reshape(batch_size, -1), dim=1, k=num_beams)
                        values = values.reshape(-1, 1)
                        indices_batch = torch.concat((indices_batch.repeat_interleave(num_beams, dim=0),
                                                      pred_indices2.reshape(-1, 1)), dim=1).reshape(batch_size, -1, indices_batch.shape[1] + 1)
        
                        indices_batch = torch.gather(indices_batch, dim=1, index=selected_idx.unsqueeze(-1).expand(-1, -1, indices_batch.shape[-1]))
                        indices_batch = indices_batch.reshape(-1, indices_batch.shape[-1])
                output_indices = indices_batch.reshape(batch_size, -1, indices_batch.shape[1])[:, 0]
            elif method == 'temperature':
                if top_k is None:
                    top_k = self.num_embeddings
                for generated_token_number in range(max_new_tokens):
                    logits = self.forward(x=indices)[:, -1, :] / (temperature + 0.0001)
                    values, top_indices_to_continue_generatation = torch.topk(logits, k=top_k, dim=1)
                    preds = torch.softmax(values, dim=-1)
                    choosed_idx = torch.multinomial(preds, num_samples=1)
                    has_eos_token = (indices == eos_token_id).any(dim=1, keepdim=True)
                    choosed_token_id = torch.gather(top_indices_to_continue_generatation, dim=1, index=choosed_idx)
                    choosed_token_id = torch.where(has_eos_token, pad_token_id, choosed_token_id)
                    indices = torch.concat((indices, choosed_token_id), dim=1)
                    if (indices == eos_token_id).any(dim=1).all():
                        break
                output_indices = indices
            else:
                raise ValueError(f"Impossible method {method}. Please choose from ('beam_search', 'temperature')")
        if was_in_training_mode == True:
            self.train()
        return output_indices
