from .utils import chess_manager, GameContext
from chess import Move
import random
import time

# Write code here that runs once
# Can do things like load models from huggingface, make connections to subprocesses, etcwenis
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
import json
import numpy as np
import chess
from pathlib import Path

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class ChessNet(nn.Module):
    def __init__(self, num_moves=4272, num_blocks=8):
        super().__init__()
        self.conv_input = nn.Conv2d(18, 128, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(128)
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(128) for _ in range(num_blocks)
        ])
        self.policy_conv = nn.Conv2d(128, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, num_moves)
        self.value_conv = nn.Conv2d(128, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(8 * 8, 256)
        self.value_fc2 = nn.Linear(256, 1)
    
    def forward(self, x):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.residual_blocks:
            x = block(x)
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        return policy, value

class ChessEngine:
    def __init__(self, repo_id="LucasHJ/chess-engine", cache_dir="./model_cache"):
        """Load model from HuggingFace"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model from {repo_id}...")
        Path(cache_dir).mkdir(exist_ok=True)
        
        # Download from HF
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename="model_best.pt",
            cache_dir=cache_dir
        )
        vocab_path = hf_hub_download(
            repo_id=repo_id,
            filename="move_vocab.json",
            cache_dir=cache_dir
        )
        
        # Load vocab
        with open(vocab_path, 'r') as f:
            vocab = json.load(f)
        self.move_to_idx = vocab['move_to_idx']
        
        # Load model
        self.model = ChessNet(num_moves=len(self.move_to_idx), num_blocks=8)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded on {self.device}")
    
    def board_to_tensor(self, board):
        """Convert board to neural network input"""
        tensor = np.zeros((18, 8, 8), dtype=np.float32)
        
        piece_to_channel = {
            chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
            chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5
        }
        
        # Pieces
        for square in range(64):
            piece = board.piece_at(square)
            if piece:
                rank = square // 8
                file = square % 8
                channel = piece_to_channel[piece.piece_type]
                if piece.color == chess.BLACK:
                    channel += 6
                tensor[channel, rank, file] = 1.0
        
        # Castling
        tensor[12, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
        tensor[13, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
        tensor[14, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
        tensor[15, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))
        
        # En passant
        if board.ep_square is not None:
            rank = board.ep_square // 8
            file = board.ep_square % 8
            tensor[16, rank, file] = 1.0
        
        # Turn
        tensor[17, :, :] = float(board.turn == chess.WHITE)
        
        return tensor
    
    def get_move_probabilities(self, board):
        """
        Get probabilities for all legal moves
        
        Returns:
            dict: {move: probability} for all legal moves
        """
        # Convert to tensor
        board_tensor = torch.FloatTensor(self.board_to_tensor(board)).unsqueeze(0)
        board_tensor = board_tensor.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            policy, value = self.model(board_tensor)
        
        # Get legal moves
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {}
        
        # Map legal moves to indices
        legal_indices = []
        legal_move_map = []
        for move in legal_moves:
            uci = move.uci()
            if uci in self.move_to_idx:
                legal_indices.append(self.move_to_idx[uci])
                legal_move_map.append(move)
        
        if not legal_indices:
            # Fallback: uniform probabilities
            return {move: 1.0 / len(legal_moves) for move in legal_moves}
        
        # Get probabilities for legal moves
        legal_logits = policy[0, legal_indices]
        probs = torch.softmax(legal_logits, dim=0).cpu().numpy()
        
        # Create probability dict
        move_probs = {move: float(prob) for move, prob in zip(legal_move_map, probs)}
        
        # Add any legal moves not in vocab with tiny probability
        for move in legal_moves:
            if move not in move_probs:
                move_probs[move] = 1e-6
        
        # Normalize
        total = sum(move_probs.values())
        move_probs = {m: p/total for m, p in move_probs.items()}
        
        return move_probs
    
    def get_best_move(self, board):
        """Get the best move for the position"""
        move_probs = self.get_move_probabilities(board)
        if not move_probs:
            return None
        
        # Return move with highest probability
        return max(move_probs.items(), key=lambda x: x[1])[0]

chess_engine = ChessEngine(repo_id="LucasHJ/chess-engine")
print("Engine ready.")

@chess_manager.entrypoint
def test_func(ctx: GameContext):
    # This gets called every time the model needs to make a move
    # Return a python-chess Move object that is a legal move for the current position

    legal_moves = list(ctx.board.generate_legal_moves())
    if not legal_moves:
        ctx.logProbabilities({})
        raise ValueError("No legal moves available")
    
    move_probs = chess_engine.get_move_probabilities(ctx.board)
    
    ctx.logProbabilities(move_probs)
    
    best_move = max(move_probs.items(), key=lambda x: x[1])[0]
    
    print(f"Selected: {best_move} (prob: {move_probs[best_move]:.3f})")
    
    return best_move


@chess_manager.reset
def reset_func(ctx: GameContext):
    # This gets called when a new game begins
    # Should do things like clear caches, reset model state, etc.
    pass
