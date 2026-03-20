"""
Mycelium Block Module (Completo: Fases 3 e 4).
Integra a Mensagem Biológica, Mecanismo Meta-Nervo e a Evolução Plástica (Areia).
"""

import math
import torch
import torch.nn as nn
from typing import Optional

from mycelium_core.core.engine import engine

class MyceliumBlock(nn.Module):
    """
    O Coração da Dualidade Pedra-Areia.
    Implementa as 4 etapas da Seção 2.3:
    1. Mensagem Biológica
    2. Mecanismo Meta-Nervo
    3. Atualização da Areia (Regra Hebbiana)
    4. Atualização Hyphal
    """
    def __init__(self, num_nodes: int, d_model: int, 
                 gamma: float = 0.99, eta: float = 0.005, delta: float = 0.2):
        """
        Hiperparâmetros baseados na Seção 7.1 (Diretrizes).
        gamma: Fator de decaimento (garante Teorema 5.1).
        eta: Taxa de aprendizagem plástica.
        delta: Limite de clipping (estabilidade de memória).
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model
        
        # --- PARÂMETROS PEDRA (W_stone) ---
        # Globais, rígidos durante inferência, treinados via Backprop global.
        self.W_stone = nn.Parameter(torch.Tensor(d_model, d_model))
        nn.init.xavier_uniform_(self.W_stone)
        self.norm = nn.LayerNorm(d_model)
        
        # Hiperparâmetros do Meta-Nervo e Areia
        self.gamma = gamma
        self.eta = eta
        self.delta = delta
        
        # --- MEMÓRIA AREIA (W_sand) ---
        # Volátil, stateful. Alocada dinamicamente no forward para suportar Batch Size.
        # Shape esperado: [Batch, N, d_model, d_model]
        self.W_sand: Optional[torch.Tensor] = None

    def reset_sand(self, batch_size: int, device: torch.device):
        """
        Inicializa/Reseta a memória Areia. Chamado no início do processo de Difusão.
        A Areia começa nula (tabula rasa) e evolui a cada timestep reverso.
        """
        self.W_sand = torch.zeros(
            (batch_size, self.num_nodes, self.d_model, self.d_model), 
            device=device, requires_grad=False
        )

    def _biological_message(self, h_l: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        """Etapa 1: Agregação via vizinhos guiada pela Pedra (Fase 3)."""
        agg_neighbors = engine.einsum('ij, bjd -> bid', A_norm, h_l)
        pre_stone = self.norm(agg_neighbors) + h_l
        m_prime = engine.gelu(engine.einsum('bid, dD -> biD', pre_stone, self.W_stone))
        return m_prime

    def _meta_nerve(self, m_prime: torch.Tensor, h_l: torch.Tensor) -> torch.Tensor:
        """
        Etapa 2: Mecanismo Meta-Nervo (g_i).
        Calcula a incerteza semântica via divergência geométrica absoluta.
        g_i = \sigma( 1/D \sum |m'_{i,d} - h^{(l)}_{i,d}| )
        """
        # abs_diff tem shape: [Batch, N, d_model]
        abs_diff = torch.abs(m_prime - h_l)
        
        # Média ao longo da dimensão d_model (D) -> Shape: [Batch, N]
        mean_diff = torch.mean(abs_diff, dim=-1)
        
        # Sigmoid para restringir g_i entre [0, 1] -> Shape: [Batch, N, 1, 1] para broadcasting
        g_i = engine.sigmoid(mean_diff).unsqueeze(-1).unsqueeze(-1)
        return g_i

    def _update_sand(self, g_i: torch.Tensor, h_l: torch.Tensor, m_prime: torch.Tensor):
        """
        Etapa 3: Evolução da memória Areia (Plasticidade Durante Inferência).
        Regra Hebbiana guiada pelo Meta-Nervo e limitada pelo Teorema 5.1.
        """
        # Produto externo de Hebb (h_i \otimes m'_i) -> Shape: [Batch, N, d_model, d_model]
        # Ativação do nodo origem vs mensagem recebida
        hebbian_update = engine.einsum('bni, bnj -> bnij', h_l, m_prime)
        
        # O gerenciador de contexto garante que a plasticidade NÃO entre no grafo de computação global
        with engine.no_grad():
            # \gamma * W_old + \eta * g_i * (Hebb)
            new_sand = (self.gamma * self.W_sand) + (self.eta * g_i * hebbian_update)
            
            # Clipping rigoroso (garantia matemática do limite da memória)
            self.W_sand = engine.clip(new_sand, -self.delta, self.delta)

    def forward(self, h_l: torch.Tensor, A_norm: torch.Tensor, is_inference: bool = True) -> torch.Tensor:
        """
        Executa o Bloco Micelial Completo.
        
        h_l: Estado atual [Batch, N, d_model]
        A_norm: Matriz do Grafo Small-World [N, N]
        is_inference: Se True, ativa a plasticidade da Areia. 
        """
        batch_size = h_l.shape[0]
        device = h_l.device
        
        if self.W_sand is None or self.W_sand.shape[0] != batch_size:
            self.reset_sand(batch_size, device)

        # 1. Mensagem Biológica
        m_prime = self._biological_message(h_l, A_norm)
        
        # 2 e 3. Meta-Nervo e Plasticidade (Ativos apenas na inferência ou simulação)
        if is_inference:
            g_i = self._meta_nerve(m_prime, h_l)
            self._update_sand(g_i, h_l, m_prime)
            
            # 4. Atualização Hyphal (Fusão Pedra-Areia)
            # h_new = h_old + (W_sand @ m_prime)
            # Einsum resolve a matriz W_sand [B, N, D, D] multiplicando o vetor m_prime [B, N, D]
            sand_contribution = engine.einsum('bnij, bnj -> bni', self.W_sand, m_prime)
            h_next = h_l + sand_contribution
        else:
            # Em treinamento puro de pedra, passamos apenas a mensagem biológica
            h_next = h_l + m_prime
            
        return h_next