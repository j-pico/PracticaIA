from collections import deque
from heapq import heappop, heappush
from typing import Deque, List, Set, Tuple

from practica import joc


class Viatger(joc.Viatger):
    def __init__(self, *args, **kwargs):
        super(Viatger, self).__init__(*args, **kwargs)
        self.__accions: List[Tuple[str, str]] | None = None

    def __planifica_bfs(self, percepcio: dict):
        mida: Tuple[int, int] = percepcio["MIDA"]
        desti: Tuple[int, int] = percepcio["DESTI"]
        parets: Set[Tuple[int, int]] = set(percepcio["PARETS"]) if percepcio["PARETS"] is not None else set()

        torn = percepcio["TORN"]
        pos_agents = dict(percepcio["AGENTS"]) if percepcio["AGENTS"] is not None else {}
        pos_inicial = pos_agents.get(torn)
        if pos_inicial is None:
            self.__accions = []
            return

        # Ocupació d'altres agents (si n'hi ha més d'un)
        ocupades: Set[Tuple[int, int]] = set()
        if len(pos_agents) > 1:
            ocupades = {pos for nom, pos in pos_agents.items() if nom != torn}

        # Estat de BFS: (pos, trail, path)
        # trail: conjunt de caselles que es consideraran paret per haver estat trepitjades en el camí.
        start_trail: frozenset[Tuple[int, int]] = frozenset()
        start_path: List[Tuple[str, str]] = []

        q: Deque[Tuple[Tuple[int, int], frozenset[Tuple[int, int]], List[Tuple[str, str]]]] = deque()
        q.append((pos_inicial, start_trail, start_path))

        visited: Set[Tuple[Tuple[int, int], frozenset[Tuple[int, int]]]] = set()
        visited.add((pos_inicial, start_trail))

        dirs = ["N", "O", "S", "E"]

        def in_bounds(p: Tuple[int, int]) -> bool:
            return 0 <= p[0] < mida[0] and 0 <= p[1] < mida[1]

        # Expandim en ordre prioritzant BOTAR, després MOURE (mateixa profunditat -> preferència per salt)
        while q:
            pos, trail, path = q.popleft()

            if pos == desti:
                self.__accions = path
                return

            blocked_now = parets | set(trail) | ocupades

            for d in dirs:
                dx, dy = joc.Laberint.MOVS[d]

                # BOTAR
                nova2 = (pos[0] + 2 * dx, pos[1] + 2 * dy)
                if in_bounds(nova2) and nova2 not in blocked_now:
                    trail2 = frozenset(set(trail) | {pos})
                    key2 = (nova2, trail2)
                    if key2 not in visited:
                        visited.add(key2)
                        q.append((nova2, trail2, path + [("BOTAR", d)]))

                # MOURE
                nova1 = (pos[0] + dx, pos[1] + dy)
                if in_bounds(nova1) and nova1 not in blocked_now:
                    trail1 = frozenset(set(trail) | {pos})
                    key1 = (nova1, trail1)
                    if key1 not in visited:
                        visited.add(key1)
                        q.append((nova1, trail1, path + [("MOURE", d)]))

        # Si no hi ha camí
        self.__accions = []

    def actua(self, percepcio: dict):
        if self.__accions is None or len(self.__accions) == 0:
            self.__planifica_bfs(percepcio)

        if self.__accions:
            acc = self.__accions.pop(0)
            return acc[0], acc[1]

        return "ESPERAR"


class AgentNoInformada(Viatger):
    pass


class AgentAEstrella(joc.Viatger):
    def __init__(self, *args, **kwargs):
        super(AgentAEstrella, self).__init__(*args, **kwargs)
        self.__accions: List[Tuple[str, str]] | None = None

    def __planifica_astar(self, percepcio: dict):
        mida: Tuple[int, int] = percepcio["MIDA"]
        desti: Tuple[int, int] = percepcio["DESTI"]
        parets: Set[Tuple[int, int]] = set(percepcio["PARETS"]) if percepcio["PARETS"] is not None else set()

        torn = percepcio["TORN"]
        pos_agents = dict(percepcio["AGENTS"]) if percepcio["AGENTS"] is not None else {}
        pos_inicial = pos_agents.get(torn)
        if pos_inicial is None:
            self.__accions = []
            return

        # Ocupació d'altres agents (si n'hi ha més d'un)
        ocupades: Set[Tuple[int, int]] = set()
        if len(pos_agents) > 1:
            ocupades = {pos for nom, pos in pos_agents.items() if nom != torn}

        def in_bounds(p: Tuple[int, int]) -> bool:
            return 0 <= p[0] < mida[0] and 0 <= p[1] < mida[1]

        def h(p: Tuple[int, int]) -> int:
            return abs(p[0] - desti[0]) + abs(p[1] - desti[1])

        start_trail: frozenset[Tuple[int, int]] = frozenset()
        start_path: List[Tuple[str, str]] = []
        g0 = 0
        f0 = g0 + h(pos_inicial)

        open_list: List[Tuple[int, int, int, Tuple[int, int], frozenset[Tuple[int, int]], List[Tuple[str, str]]]] = []
        heappush(open_list, (f0, 1, g0, pos_inicial, start_trail, start_path))

        gscore: dict[Tuple[Tuple[int, int], frozenset[Tuple[int, int]]], int] = {}
        gscore[(pos_inicial, start_trail)] = 0

        dirs = ["N", "O", "S", "E"]

        while open_list:
            f, _, g, pos, trail, path = heappop(open_list)

            if pos == desti:
                self.__accions = path
                return

            if g > gscore.get((pos, trail), float("inf")):
                continue

            blocked_now = parets | set(trail) | ocupades

            for d in dirs:
                dx, dy = joc.Laberint.MOVS[d]

                # Proposta BOTAR (cost 2)
                nova2 = (pos[0] + 2 * dx, pos[1] + 2 * dy)
                if in_bounds(nova2) and nova2 not in blocked_now:
                    trail2 = frozenset(set(trail) | {pos})
                    g2 = g + 2
                    key2 = (nova2, trail2)
                    if g2 < gscore.get(key2, float("inf")):
                        gscore[key2] = g2
                        f2 = g2 + h(nova2)
                        # tie=0 per prioritzar BOTAR a igualtat de f
                        heappush(open_list, (f2, 0, g2, nova2, trail2, path + [("BOTAR", d)]))

                # Proposta MOURE (cost 1)
                nova1 = (pos[0] + dx, pos[1] + dy)
                if in_bounds(nova1) and nova1 not in blocked_now:
                    trail1 = frozenset(set(trail) | {pos})
                    g1 = g + 1
                    key1 = (nova1, trail1)
                    if g1 < gscore.get(key1, float("inf")):
                        gscore[key1] = g1
                        f1 = g1 + h(nova1)
                        heappush(open_list, (f1, 1, g1, nova1, trail1, path + [("MOURE", d)]))

        self.__accions = []

    def actua(self, percepcio: dict):
        if self.__accions is None or len(self.__accions) == 0:
            self.__planifica_astar(percepcio)

        if self.__accions:
            acc = self.__accions.pop(0)
            return acc[0], acc[1]

        return "ESPERAR"


class AgentMinimax(joc.Viatger):
    def __init__(self, *args, profunditat: int = 4, **kwargs):
        super(AgentMinimax, self).__init__(*args, **kwargs)
        self.__accions: List[Tuple[str, str]] | None = None
        self.__prof = profunditat

    def __planifica_minimax(self, percepcio: dict):
        mida: Tuple[int, int] = percepcio["MIDA"]
        desti: Tuple[int, int] = percepcio["DESTI"]
        parets: Set[Tuple[int, int]] = set(percepcio["PARETS"]) if percepcio["PARETS"] is not None else set()

        torn = percepcio["TORN"]
        pos_agents = dict(percepcio["AGENTS"]) if percepcio["AGENTS"] is not None else {}
        pos_me = pos_agents.get(torn)
        altres = [n for n in pos_agents.keys() if n != torn]

        # Fallbacks de seguretat per evitar quedarnos sense moviments
        if pos_me is None or not altres:
            v = Viatger()
            v.nom = self.nom
            v._Viatger__planifica_bfs(percepcio)  # type: ignore[attr-defined]
            self.__accions = v._Viatger__accions  # type: ignore[attr-defined]
            return

        nom_opp = altres[0]
        pos_opp = pos_agents[nom_opp]

        dirs = ["N", "O", "S", "E"]

        def in_bounds(p: Tuple[int, int]) -> bool:
            return 0 <= p[0] < mida[0] and 0 <= p[1] < mida[1]

        def heuristica(p_me: Tuple[int, int], p_opp: Tuple[int, int]) -> int:
            # Millor com més a prop estigui jo i més lluny estigui l'altre
            d_me = abs(p_me[0] - desti[0]) + abs(p_me[1] - desti[1])
            d_opp = abs(p_opp[0] - desti[0]) + abs(p_opp[1] - desti[1])
            return d_opp - d_me

        def heuristica_adv(p_me: Tuple[int, int], p_opp: Tuple[int, int], walls: Set[Tuple[int, int]]) -> int:
            d_me = abs(p_me[0] - desti[0]) + abs(p_me[1] - desti[1])
            d_opp = abs(p_opp[0] - desti[0]) + abs(p_opp[1] - desti[1])

            blocked_me = parets | set(walls) | {p_opp}
            blocked_opp = parets | set(walls) | {p_me}

            def inb(p: Tuple[int, int]) -> bool:
                return 0 <= p[0] < mida[0] and 0 <= p[1] < mida[1]

            def mobility(pos: Tuple[int, int], blocked: Set[Tuple[int, int]]) -> int:
                m = 0
                for dd in dirs:
                    dx, dy = joc.Laberint.MOVS[dd]
                    p1 = (pos[0] + dx, pos[1] + dy)
                    p2 = (pos[0] + 2 * dx, pos[1] + 2 * dy)
                    if inb(p1) and p1 not in blocked:
                        m += 1
                    if inb(p2) and p2 not in blocked:
                        m += 1
                return m

            mob_me = mobility(p_me, blocked_me)
            mob_opp = mobility(p_opp, blocked_opp)

            return (d_opp - d_me) * 10 + (mob_me - mob_opp)

        def genera_movs(pos_act: Tuple[int, int], pos_altre: Tuple[int, int], walls: Set[Tuple[int, int]]):
            blocked = parets | set(walls) | {pos_altre}
            # Cada moviment és (accio, direccio, nova_pos, nova_paret)
            movs: List[Tuple[str, str, Tuple[int, int], Tuple[int, int]]] = []
            for d in dirs:
                dx, dy = joc.Laberint.MOVS[d]

                # BOTAR (prioritzar a igualtat)
                p2 = (pos_act[0] + 2 * dx, pos_act[1] + 2 * dy)
                if in_bounds(p2) and p2 not in blocked:
                    movs.append(("BOTAR", d, p2, pos_act))

                # MOURE
                p1 = (pos_act[0] + dx, pos_act[1] + dy)
                if in_bounds(p1) and p1 not in blocked:
                    movs.append(("MOURE", d, p1, pos_act))

                # POSAR_PARET (no sobre el destí per no bloquejar-lo completament)
                w1 = (pos_act[0] + dx, pos_act[1] + dy)
                if in_bounds(w1) and w1 not in blocked and w1 != desti:
                    movs.append(("POSAR_PARET", d, pos_act, w1))

            return movs

        INF = 10**9

        from functools import lru_cache

        @lru_cache(maxsize=None)
        def mm(pos_me_c: Tuple[int, int], pos_opp_c: Tuple[int, int], walls_fs: frozenset, depth: int, max_turn: bool, alpha: int, beta: int):
            walls_set = set(walls_fs)

            # Terminal per victòria immediata
            if pos_me_c == desti:
                return INF
            if pos_opp_c == desti:
                return -INF
            if depth == 0:
                return heuristica_adv(pos_me_c, pos_opp_c, walls_set)

            if max_turn:
                best = -INF
                for acc, d, np, new_wall in genera_movs(pos_me_c, pos_opp_c, walls_set):
                    if acc == "POSAR_PARET":
                        next_pos_me = pos_me_c
                        next_walls = frozenset(walls_set | {new_wall})
                    else:
                        next_pos_me = np
                        next_walls = frozenset(walls_set | {new_wall})
                    val = mm(next_pos_me, pos_opp_c, next_walls, depth - 1, False, alpha, beta)
                    if val > best:
                        best = val
                    if best > alpha:
                        alpha = best
                    if beta <= alpha:
                        break
                return best
            else:
                best = INF
                for acc, d, np, new_wall in genera_movs(pos_opp_c, pos_me_c, walls_set):
                    if acc == "POSAR_PARET":
                        next_pos_opp = pos_opp_c
                        next_walls = frozenset(walls_set | {new_wall})
                    else:
                        next_pos_opp = np
                        next_walls = frozenset(walls_set | {new_wall})
                    val = mm(pos_me_c, next_pos_opp, next_walls, depth - 1, True, alpha, beta)
                    if val < best:
                        best = val
                    if best < beta:
                        beta = best
                    if beta <= alpha:
                        break
                return best

        # Selecció d'acció al node arrel
        millor_val = -INF
        millor_accio: Tuple[str, str] | None = None
        walls0 = frozenset()

        for acc, d, np, new_wall in genera_movs(pos_me, pos_opp, set()):
            if acc == "POSAR_PARET":
                next_pos_me = pos_me
                walls0 = frozenset({new_wall})
            else:
                next_pos_me = np
                walls0 = frozenset({pos_me})
            val = mm(next_pos_me, pos_opp, walls0, self.__prof - 1, False, -INF, INF)
            if val > millor_val:
                millor_val = val
                millor_accio = (acc, d)

        if millor_accio is not None:
            self.__accions = [millor_accio]
        else:
            # si no hi ha moviments, fem fallback a BFS per avançar
            v = Viatger()
            v.nom = self.nom
            v._Viatger__planifica_bfs(percepcio)  # type: ignore[attr-defined]
            self.__accions = v._Viatger__accions  # type: ignore[attr-defined]

    def actua(self, percepcio: dict):
        # Jugada inmediata ganadora si existe
        torn = percepcio["TORN"]
        pos_agents = dict(percepcio["AGENTS"]) if percepcio["AGENTS"] is not None else {}
        mida: Tuple[int, int] = percepcio["MIDA"]
        desti: Tuple[int, int] = percepcio["DESTI"]
        parets: Set[Tuple[int, int]] = set(percepcio["PARETS"]) if percepcio["PARETS"] is not None else set()
        pos_me = pos_agents.get(torn)
        if pos_me is not None:
            ample, alt = mida
            def in_bounds(p: Tuple[int, int]) -> bool:
                return 0 <= p[0] < ample and 0 <= p[1] < alt
            for d in ["N", "O", "S", "E"]:
                dx, dy = joc.Laberint.MOVS[d]
                # Probar MOURE directo a destino
                p1 = (pos_me[0] + dx, pos_me[1] + dy)
                if p1 == desti and in_bounds(p1) and (p1 not in parets) and all(p1 != p for n,p in pos_agents.items() if n != torn):
                    return "MOURE", d
                # Probar BOTAR directo a destino
                p2 = (pos_me[0] + 2*dx, pos_me[1] + 2*dy)
                if p2 == desti and in_bounds(p2) and (p2 not in parets) and all(p2 != p for n,p in pos_agents.items() if n != torn):
                    return "BOTAR", d

        if self.__accions is None or len(self.__accions) == 0:
            self.__planifica_minimax(percepcio)

        if self.__accions:
            acc = self.__accions.pop(0)
            return acc[0], acc[1]

        return "ESPERAR"
