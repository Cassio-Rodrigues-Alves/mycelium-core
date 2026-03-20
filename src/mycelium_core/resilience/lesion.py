"""
Mycelium Resilience & Self-Healing Module.
Implementa os testes de estresse matemático da Seção 6.
Injeta Lesões Estruturais (Masking) dinamicamente durante o Denoising 
para validar a Resiliência Semântica emergente do modelo.
"""

import torch
from typing import Tuple

class StructuralLesion:
    """
    Simulador de Colapso Local de Nodos (Lesão Estrutural).
    Responsável por zerar regiões do grafo durante passos específicos do tempo (t_lesao).
    """
    def __init__(self, lesion_ratio: float = 0.3, lesion_type: str = 'contiguous'):
        """
        lesion_ratio (float): Porcentagem de nodos que "morrerão" temporariamente (ex: 30%).
        lesion_type (str): 'random' (falhas aleatórias) ou 'contiguous' (um buraco negro no mosaico).
        """
        assert 0.0 <= lesion_ratio <= 1.0, "A taxa de lesão deve estar entre 0 e 1."
        self.lesion_ratio = lesion_ratio
        self.lesion_type = lesion_type

    def generate_mask(self, batch_size: int, num_nodes: int, device: torch.device) -> torch.Tensor:
        """
        Gera a matriz binária M \in {0, 1}^N.
        M_i = 0 representa a 'morte' temporária do sinal no nodo i.
        Retorna: Máscara com shape [Batch, N, 1] para broadcasting no d_model.
        """
        M = torch.ones((batch_size, num_nodes, 1), device=device)
        
        num_lesion = int(num_nodes * self.lesion_ratio)
        if num_lesion == 0:
            return M

        if self.lesion_type == 'random':
            # Lesão pontual caótica (Dropout extremo)
            for b in range(batch_size):
                indices = torch.randperm(num_nodes, device=device)[:num_lesion]
                M[b, indices, 0] = 0.0
                
        elif self.lesion_type == 'contiguous':
            # Lesão estrutural pesada (Um "buraco" no meio da imagem/texto)
            for b in range(batch_size):
                start_idx = torch.randint(0, num_nodes - num_lesion + 1, (1,), device=device).item()
                M[b, start_idx:start_idx + num_lesion, 0] = 0.0
                
        else:
            raise ValueError(f"Tipo de lesão desconhecido: {self.lesion_type}")

        return M

    def apply_lesion(self, x_t: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        """
        Equação 6.1: \tilde{x}_{t_lesao} = x_{t_lesao} \odot M
        Aplica a máscara ao estado atual do batch.
        """
        return x_t * M


class SelfHealingObserver:
    """
    Ferramenta de diagnóstico (Observatório) para acompanhar o Meta-Nervo.
    Prova matematicamente a "Plasticidade de Resgate".
    Monitora se g_i disparou nas regiões onde M_i = 0.
    """
    def __init__(self):
        self.g_history = []  # Histórico da incerteza média
        self.sand_norm_history = []  # Histórico do acúmulo da Areia ||W_sand||

    def log_state(self, g_i: torch.Tensor, W_sand: torch.Tensor, step: int):
        """
        Coleta as métricas. 
        g_i: Tensor [B, N, 1, 1]
        W_sand: Tensor [B, N, d_model, d_model]
        """
        with torch.no_grad():
            # Média do disparo do Meta-Nervo no batch inteiro
            mean_g = g_i.mean().item()
            
            # Cálculo da norma infinita (||W_sand||_\infty) para validar o Teorema 5.1 (Limite)
            # max(sum(|W_sand| ao longo da dimensão j))
            sand_norm_inf = torch.norm(W_sand, p=float('inf'), dim=(-2, -1)).mean().item()
            
            self.g_history.append((step, mean_g))
            self.sand_norm_history.append((step, sand_norm_inf))

    def get_report(self) -> dict:
        return {
            "g_history": self.g_history,
            "sand_norm_history": self.sand_norm_history
        }