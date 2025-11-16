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

class SEBlock(nn.Module):
    """Squeeze-and-Excitation: Channel attention mechanism"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x):
        B, C, _, _ = x.size()
        # Global average pooling
        squeeze = x.view(B, C, -1).mean(dim=2)
        # Channel attention
        excitation = torch.sigmoid(self.fc2(F.relu(self.fc1(squeeze))))
        return x * excitation.view(B, C, 1, 1)


class ImprovedResidualBlock(nn.Module):
    """Residual block with SE attention and dropout"""
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)  # ✅ Attention
        self.dropout = nn.Dropout2d(dropout)  # ✅ Regularization
    
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)  # Apply channel attention
        out += residual
        return F.relu(out)


class ChessNet(nn.Module):
    """
    Improved chess network with:
    - SE blocks for better feature learning
    - Deeper and wider architecture
    - Better regularization
    """
    def __init__(self, num_moves=4272, num_blocks=10, channels=256, dropout=0.15):
        super().__init__()
        
        # Wider initial convolution (18 → 256 channels)
        self.conv_input = nn.Conv2d(18, channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(channels)
        
        # Deeper residual tower (12 blocks instead of 8)
        self.residual_blocks = nn.ModuleList([
            ImprovedResidualBlock(channels, dropout) for _ in range(num_blocks)
        ])
        
        # Improved policy head (move prediction)
        self.policy_conv = nn.Conv2d(channels, 64, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(64)
        self.policy_fc = nn.Linear(64 * 8 * 8, num_moves)
        self.policy_dropout = nn.Dropout(dropout)
        
    
    def forward(self, x):
        # Input processing
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        # Residual tower with attention
        for block in self.residual_blocks:
            x = block(x)
        
        # Policy head (which move to play)
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_dropout(policy)
        policy = self.policy_fc(policy)
        
        return policy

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
        self.model = ChessNet(num_moves=len(self.move_to_idx), num_blocks=10, channels=256, dropout=0.15)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.float()
        self.model.eval()
        
        self.position_history = []
        self.move_history = []  
        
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
            policy = self.model(board_tensor)
        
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
    
    def count_material(self, board):
        """Count material for position evaluation"""
        piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 0
        }
        
        material = 0
        for square in range(64):
            piece = board.piece_at(square)
            if piece:
                value = piece_values[piece.piece_type]
                if piece.color == chess.WHITE:
                    material += value
                else:
                    material -= value
        
        # Return from current player's perspective
        return material if board.turn == chess.WHITE else -material
    
    def detect_repetition(self, board):
        """
        Check if current position appeared recently
        Returns: number of times this position appeared in last 8 moves
        """
        current_fen = board.fen().split()[0]  # Just position, ignore move counters
        
        # Check last 8 positions
        recent_positions = self.position_history[-8:]
        repetition_count = sum(1 for pos in recent_positions if pos == current_fen)
        
        return repetition_count
    
    def hybrid_search(self, board, top_n=4, allowed_moves=None):
        """
        Hybrid NN + Search: NN suggests moves, search evaluates them
        
        Args:
            board: Current position
            top_n: How many top NN moves to evaluate
            allowed_moves: Dict of {move: prob} to consider (pre-filtered)
        
        Returns:
            Best move after 1-ply search
        """
        # Use provided moves or get all moves
        if allowed_moves is None:
            allowed_moves = self.get_move_probabilities(board)
        
        if not allowed_moves:
            # Emergency fallback
            allowed_moves = self.get_move_probabilities(board)
        
        # Sort by probability
        sorted_moves = sorted(allowed_moves.items(), key=lambda x: -x[1])
        top_moves = sorted_moves[:top_n]
        
        best_move = None
        best_score = -9999
        
        
        # Evaluate each candidate with 1-ply search
        for move, nn_prob in top_moves:
            board.push(move)
            
            # Check for immediate game over
            if board.is_game_over():
                result = board.result()
                if result == "1-0":
                    score = 1000 if board.turn == chess.BLACK else -1000
                elif result == "0-1":
                    score = 1000 if board.turn == chess.WHITE else -1000
                else:
                    score = 0
            else:
                # Look ahead - evaluate opponent's best response
                opp_move_probs = self.get_move_probabilities(board)
                opp_sorted = sorted(opp_move_probs.items(), key=lambda x: -x[1])
                
                # Assume opponent plays their best move (from top 3)
                worst_material = 9999
                for opp_move, _ in opp_sorted[:3]:
                    board.push(opp_move)
                    material = self.count_material(board)
                    worst_material = min(worst_material, material)
                    board.pop()
                
                score = worst_material
            
            board.pop()
            
            # Combine search score + NN confidence (70% search, 30% NN)
            final_score = 0.7 * score + 0.3 * (10 * nn_prob)
            
            if final_score > best_score:
                best_score = final_score
                best_move = move
        
        # Should always have a move since we filtered beforehand
        return best_move if best_move else top_moves[0][0]
    
    def get_best_move(self, board):
        """
        Main move selection with repetition detection
        
        Strategy:
        - Check if move_history[0] == move_history[2] (bot repeating same move)
        - If repeating: Use search to find move NOT in move_history
        - Otherwise: Use pure NN (fast)
        """
        # Check if bot is repeating its own moves
        if self.detect_repetition(board)>=2 or (len(self.move_history) >= 3 and self.move_history[-1] == self.move_history[-3]):
            
            # Get NN recommendations
            move_probs = self.get_move_probabilities(board)
            
            # Filter out moves that are in our move history
            allowed_moves = {
                move: prob for move, prob in move_probs.items() 
                if move.uci() not in self.move_history
            }
            
            
            if not allowed_moves:
                allowed_moves = move_probs
            
            return self.hybrid_search(board, top_n=4, allowed_moves=allowed_moves)
        
        # Otherwise use pure neural net (fast path)
        move_probs = self.get_move_probabilities(board)
        return max(move_probs.items(), key=lambda x: x[1])[0]
    
    def update_history(self, board, move):
        """Track position and move history (only bot's own moves)"""
        position_fen = board.fen().split()[0]
        self.position_history.append(position_fen)
        self.move_history.append(move.uci())
        
        # Keep only last 20 positions
        if len(self.position_history) > 20:
            self.position_history.pop(0)
        
        # Keep only last 20 moves
        if len(self.move_history) > 20:
            self.move_history.pop(0)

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
    
    best_move = chess_engine.get_best_move(ctx.board)
    
    chess_engine.update_history(ctx.board, best_move)
    
    move_probs = chess_engine.get_move_probabilities(ctx.board)
    ctx.logProbabilities(move_probs)
    
    print(f"Selected: {best_move} (prob: {move_probs[best_move]:.3f})")
    
    return best_move


@chess_manager.reset
def reset_func(ctx: GameContext):
    # This gets called when a new game begins
    # Should do things like clear caches, reset model state, etc.
    chess_engine.position_history = []
    chess_engine.move_history = []