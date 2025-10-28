from queue import Queue, PriorityQueue
from practica.estat import Estat
from practica import joc


# =============== 1 CERCA NO INFORMADA (BFS) ===============
class AgentNoInformada(joc.Viatger):
    def __init__(self, *args, **kwargs):
        super(AgentNoInformada, self).__init__(*args, **kwargs)
        self.__accions = None
        self.__tancats = None

    def __construeix_estat(self, percepcio: dict) -> Estat:
        nom = self.nom
        parets = set(percepcio["PARETS"])
        desti = tuple(percepcio["DESTI"])
        mida = tuple(percepcio["MIDA"])
        pos_agent = percepcio["AGENTS"][nom]
        return Estat(pos_agent, desti, parets, mida)


    def __cerca_bfs(self, s0: Estat):
        self.__tancats = set()
        q = Queue()
        q.put(s0)

        meta = None
        while not q.empty():
            actual = q.get()
            if actual in self.__tancats:
                continue

            if actual.es_meta():
                meta = actual
                break

            for fill in actual.genera_fills():
                # En no informada NO priorizamos por heurística
                q.put(fill)

            self.__tancats.add(actual)

        if meta and meta.es_meta():
            self.__accions = meta.accions_previes

    def actua(self, percepcio: dict):
        # Si no es nuestro turno (entorno multiagente), esperamos.
        if percepcio["TORN"] != self.nom:
            return "ESPERAR", None

        if self.__accions is None:
            s0 = self.__construeix_estat(percepcio)
            self.__cerca_bfs(s0)

        if self.__accions:
            acc = self.__accions.pop(0)
            return acc[0], acc[1]
        return "ESPERAR", None


# =============== 2 CERCA INFORMADA (A*) ===============
class AgentAEstrella(joc.Viatger):
    def __init__(self, *args, **kwargs):
        super(AgentAEstrella, self).__init__(*args, **kwargs)
        self.__accions = None
        self.__tancats = None
        self.__frontera = None

    def __construeix_estat(self, percepcio: dict) -> Estat:
        nom = self.nom
        parets = set(percepcio["PARETS"])
        desti = tuple(percepcio["DESTI"])
        mida = tuple(percepcio["MIDA"])
        pos_agent = percepcio["AGENTS"][nom]
        return Estat(pos_agent, desti, parets, mida)


    def __cerca_astar(self, s0: Estat):
        self.__tancats = set()
        self.__frontera = PriorityQueue()
        self.__frontera.put((s0.calc_heuristica(), s0))

        meta = None
        while not self.__frontera.empty():
            _, actual = self.__frontera.get()
            if actual in self.__tancats:
                continue

            if actual.es_meta():
                meta = actual
                break

            for fill in actual.genera_fills():
                self.__frontera.put((fill.calc_heuristica(), fill))

            self.__tancats.add(actual)

        if meta and meta.es_meta():
            self.__accions = meta.accions_previes

    def actua(self, percepcio: dict):
        
        if percepcio["TORN"] != self.nom:
            return "ESPERAR", None

        if self.__accions is None:
            s0 = self.__construeix_estat(percepcio)
            self.__cerca_astar(s0)

        if self.__accions:
            acc = self.__accions.pop(0)
            return acc[0], acc[1]
        return "ESPERAR", None


# =============== 3) MINIMAX AMB PODA α–β ===============
class AgentMinimax(joc.Viatger):
    def __init__(self, profunditat=3, *args, **kwargs):
        super(AgentMinimax, self).__init__(*args, **kwargs)
        self.__prof = profunditat

    # --- Construcció d'estat del JUGADOR MAX (aquest agent) ---
    def __estat_des_de_percepcio(self, percepcio: dict) -> Estat:
        nom = self.nom
        parets = set(percepcio["PARETS"])
        desti = tuple(percepcio["DESTI"])
        mida = tuple(percepcio["MIDA"])
        agents_pos = percepcio["AGENTS"]
        pos_max = agents_pos[nom]
        obstacles = {pos for ag, pos in agents_pos.items() if ag != nom}
        return Estat(pos_max, desti, parets, mida, obstacles)

    # --- Avaluació (funció d'utilitat) ---
    # Segons el guion, usarem una heurística simple basada en Manhattan al destí,
    # consistente con A*, sin añadir nada externo.
    def __valor(self, estat: Estat) -> int:
        # Menor distància -> millor (MAX vol apropar-se a DESTI)
        px, py = estat.pos_agent
        dx, dy = estat.desti
        return -(abs(px - dx) + abs(py - dy))  # negada per maximitzar proximitat

    # --- Generació de fills per un "oponent" sintètic ---
    # L'oponent col·loca parets (POSAR_PARET) de forma a perjudicar (simple).
    # No cridam joc.py: fem servir la nostra classe Estat i accions permeses.
    def __fills_oponent(self, estat: Estat):
        fills = []
        for acc in estat.accions_possibles:
            # Permetem les tres accions; l'oponent cerca "empitjorar" MAX.
            e, c = estat.transicio(acc)
            e.pes += c
            e.accions_previes.append(acc)
            fills.append(e)
        return fills

    # --- Minimax amb α–β sobre Estat ---
    def __minimax(self, estat: Estat, fondaria: int, alpha: float, beta: float, max_turn: bool):
        # Atur: meta o fondaria
        if fondaria == 0 or estat.es_meta():
            return self.__valor(estat), None

        millor_accio = None

        if max_turn:
            millor = float("-inf")
            for acc in estat.accions_possibles:
                e, c = estat.transicio(acc)
                e.pes += c
                e.accions_previes.append(acc)
                val, _ = self.__minimax(e, fondaria - 1, alpha, beta, False)
                if val > millor:
                    millor, millor_accio = val, acc
                alpha = max(alpha, millor)
                if beta <= alpha:
                    break  # poda
            return millor, millor_accio
        else:
            pitjor = float("inf")
            for e in self.__fills_oponent(estat):
                val, _ = self.__minimax(e, fondaria - 1, alpha, beta, True)
                if val < pitjor:
                    pitjor = val
                beta = min(beta, pitjor)
                if beta <= alpha:
                    break  # poda
            return pitjor, None

    def actua(self, percepcio: dict):
        # El joc pot ser multijugador; només actuam si és el nostre torn
        if percepcio["TORN"] != self.nom:
            return "ESPERAR", None

        estat_ini = self.__estat_des_de_percepcio(percepcio)
        _, acc = self.__minimax(estat_ini, self.__prof, float("-inf"), float("inf"), True)

        if acc is None:
            return "ESPERAR", None
        return acc[0], acc[1]
