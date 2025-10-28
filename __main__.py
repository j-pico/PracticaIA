from practica import agent, joc


def main():
    mida = (10, 10)

    # Dos agentes Minimax con nombres únicos para evitar colisiones en el diccionario AGENTS
    agents = [
        agent.AgentAEstrella(nom="AGENTA")
    ]

    # Sin paredes para pruebas de turno alternado y movimiento claro
    lab = joc.Laberint(agents, mida_taulell=mida)
    lab.comencar()


if __name__ == "__main__":
    main()
