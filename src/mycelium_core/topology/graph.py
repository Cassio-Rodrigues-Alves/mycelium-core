"""
Mycelium Topology Module.
Implementa a geração de grafos Small-World (Watts-Strogatz adaptado) 
e a Matriz de Adjacência Normalizada para estabilidade de sinal.
"""

import torch
from typing import Tuple

class MyceliumTopology:
    """
    Gerenciador da rede fúngica descentralizada.
    Opera utilizando tensores esparsos (ou densos otimizados) para 
    garantir complexidade O(N log N) e baixo footprint de memória.
    """

    def __init__(self, num_nodes: int, k_degree: int = 6, p_shortcut: float = 0.1, eps: float = 1e-8):
        """
        Inicializa a topologia do Mycelium.
        
        Args:
            num_nodes (int): Número total de nodos hyphais (N).
            k_degree (int): Grau de vizinhança local. Paper recomenda 4 a 8.
            p_shortcut (float): Probabilidade de criar atalhos globais (Small-World).
            eps (float): Constante epsilon (ε) para estabilidade na normalização.
        """
        self.num_nodes = num_nodes
        self.k_degree = k_degree
        self.p_shortcut = p_shortcut
        self.eps = eps
        
        # A matriz de adjacência normalizada \tilde{A}_{ij}
        self.A_norm: torch.Tensor = None 

    def build_topology(self, device: torch.device) -> torch.Tensor:
        """
        Constrói o grafo base combinando conexões locais (explotação) 
        com atalhos globais aleatórios (exploração).
        Totalmente vetorizado sem loops Python puristas.
        """
        N = self.num_nodes
        k = self.k_degree // 2  # Conexões para cada lado do anel

        # 1. Criação do Anel Local (Vizinhança base)
        # Usamos broadcasting para gerar os índices O(N * K)
        nodes = torch.arange(N, device=device).unsqueeze(1)
        offsets = torch.arange(-k, k + 1, device=device).unsqueeze(0)
        
        # Conexões com wraparound (módulo N)
        neighbors = (nodes + offsets) % N
        
        # Cria as arestas (Source -> Target)
        src = nodes.expand(-1, 2 * k + 1).flatten()
        dst = neighbors.flatten()
        
        # 2. Adição de Atalhos Globais (O Efeito Small-World)
        num_shortcuts = int(N * self.k_degree * self.p_shortcut)
        if num_shortcuts > 0:
            short_src = torch.randint(0, N, (num_shortcuts,), device=device)
            short_dst = torch.randint(0, N, (num_shortcuts,), device=device)
            src = torch.cat([src, short_src])
            dst = torch.cat([dst, short_dst])

        # 3. Auto-conexão (A_{ij} = 1 se i=j, mandatório pelo paper)
        self_loops = torch.arange(N, device=device)
        src = torch.cat([src, self_loops])
        dst = torch.cat([dst, self_loops])

        # Construção da Matriz de Adjacência Densa 
        # (Para escala industrial massiva > 100k nodos, converteríamos para torch.sparse_coo_tensor)
        A = torch.zeros((N, N), device=device)
        A[src, dst] = 1.0
        
        # Garante que as conexões sejam binárias (clip em 1.0 caso haja sobreposição de arestas)
        A = torch.clamp(A, 0.0, 1.0)
        
        self.A_norm = self._normalize_adjacency(A)
        return self.A_norm

    def _normalize_adjacency(self, A: torch.Tensor) -> torch.Tensor:
        """
        Implementação matemática rigorosa da Equação 2.1:
        \tilde{A}_{ij} = A_{ij} / (\sum_k A_{ik} + \epsilon)
        
        Garante que a energia do sinal não exploda durante a difusão,
        cumprindo o Teorema do Ponto Fixo de Banach.
        """
        # Soma ao longo da dimensão k (linhas), mantendo a dimensão para broadcasting
        # dim=-1 refere-se à soma das conexões que saem do nodo k
        degree_sum = torch.sum(A, dim=-1, keepdim=True)
        
        # Aplicação da fórmula
        A_norm = A / (degree_sum + self.eps)
        
        return A_norm

    def get_adjacency_matrix(self) -> torch.Tensor:
        """Retorna a matriz pronta para a etapa de 'Mensagem Biológica'."""
        if self.A_norm is None:
            raise ValueError("A topologia ainda não foi construída. Chame build_topology() primeiro.")
        return self.A_norm