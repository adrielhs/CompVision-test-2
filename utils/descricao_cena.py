"""
Módulo de descrição de cena.
Analisa os objetos detectados pelo YOLO e gera uma descrição textual da cena.
"""

from collections import Counter

# Mapeamento de classes COCO para português
NOMES_PT = {
    "person":         "pessoa",
    "bicycle":        "bicicleta",
    "car":            "carro",
    "motorcycle":     "moto",
    "airplane":       "avião",
    "bus":            "ônibus",
    "train":          "trem",
    "truck":          "caminhão",
    "boat":           "barco",
    "traffic light":  "semáforo",
    "fire hydrant":   "hidrante",
    "stop sign":      "placa de pare",
    "parking meter":  "parquímetro",
    "bench":          "banco",
    "bird":           "pássaro",
    "cat":            "gato",
    "dog":            "cachorro",
    "horse":          "cavalo",
    "sheep":          "ovelha",
    "cow":            "vaca",
    "elephant":       "elefante",
    "bear":           "urso",
    "zebra":          "zebra",
    "giraffe":        "girafa",
    "backpack":       "mochila",
    "umbrella":       "guarda-chuva",
    "handbag":        "bolsa",
    "tie":            "gravata",
    "suitcase":       "mala",
    "frisbee":        "frisbee",
    "skis":           "esquis",
    "snowboard":      "snowboard",
    "sports ball":    "bola",
    "kite":           "pipa",
    "baseball bat":   "taco de baseball",
    "baseball glove": "luva de baseball",
    "skateboard":     "skate",
    "surfboard":      "prancha de surf",
    "tennis racket":  "raquete",
    "bottle":         "garrafa",
    "wine glass":     "taça",
    "cup":            "copo/xícara",
    "fork":           "garfo",
    "knife":          "faca",
    "spoon":          "colher",
    "bowl":           "tigela",
    "banana":         "banana",
    "apple":          "maçã",
    "sandwich":       "sanduíche",
    "orange":         "laranja",
    "broccoli":       "brócolis",
    "carrot":         "cenoura",
    "hot dog":        "cachorro-quente",
    "pizza":          "pizza",
    "donut":          "rosquinha",
    "cake":           "bolo",
    "chair":          "cadeira",
    "couch":          "sofá",
    "potted plant":   "planta",
    "bed":            "cama",
    "dining table":   "mesa",
    "toilet":         "vaso sanitário",
    "tv":             "televisão",
    "laptop":         "notebook",
    "mouse":          "mouse",
    "remote":         "controle remoto",
    "keyboard":       "teclado",
    "cell phone":     "celular",
    "microwave":      "micro-ondas",
    "oven":           "forno",
    "toaster":        "torradeira",
    "sink":           "pia",
    "refrigerator":   "geladeira",
    "book":           "livro",
    "clock":          "relógio",
    "vase":           "vaso",
    "scissors":       "tesoura",
    "teddy bear":     "urso de pelúcia",
    "hair drier":     "secador",
    "toothbrush":     "escova de dente",
}

# Categorias para contexto da cena
CATEGORIAS = {
    "ambiente_escritorio": {"laptop","keyboard","mouse","tv","book","chair","dining table","couch"},
    "ambiente_cozinha":    {"bottle","cup","fork","knife","spoon","bowl","microwave","oven","sink","refrigerator"},
    "ambiente_externo":    {"car","bicycle","motorcycle","bus","truck","traffic light","stop sign","bench"},
    "presenca_pessoas":    {"person"},
    "animais":             {"bird","cat","dog","horse","cow","elephant","bear","zebra","giraffe","sheep"},
    "eletronicos":         {"laptop","cell phone","tv","keyboard","mouse","remote"},
}


class DescricaoCena:
    def __init__(self):
        self._historico = []  # últimas N detecções para suavizar
        self._max_hist  = 5

    def atualizar(self, objetos_detectados: list[str]):
        """objetos_detectados: lista de nomes de classe COCO do frame atual."""
        self._historico.append(objetos_detectados)
        if len(self._historico) > self._max_hist:
            self._historico.pop(0)

    def gerar_descricao(self) -> str:
        """Retorna string descritiva da cena atual."""
        if not self._historico:
            return "Cena vazia."

        # Conta frequência nos últimos frames para estabilidade
        todos = [obj for frame in self._historico for obj in frame]
        contagem = Counter(todos)

        # Filtra objetos que aparecem em pelo menos metade dos frames recentes
        threshold = max(1, len(self._historico) // 2)
        estaveis  = {k: v for k, v in contagem.items() if v >= threshold}

        if not estaveis:
            return "Cena vazia."

        partes = []

        # Pessoas
        n_pessoas = estaveis.get("person", 0)
        if n_pessoas == 1:   partes.append("1 pessoa")
        elif n_pessoas > 1:  partes.append(f"{n_pessoas} pessoas")

        # Outros objetos em português
        outros = {k: v for k, v in estaveis.items() if k != "person"}
        for nome_en, qtd in sorted(outros.items(), key=lambda x: -x[1])[:5]:
            nome_pt = NOMES_PT.get(nome_en, nome_en)
            if qtd > 1:
                partes.append(f"{qtd}x {nome_pt}")
            else:
                partes.append(nome_pt)

        # Contexto do ambiente
        classes_presentes = set(estaveis.keys())
        contextos = []
        if classes_presentes & CATEGORIAS["ambiente_escritorio"]:
            contextos.append("escritório/sala")
        elif classes_presentes & CATEGORIAS["ambiente_cozinha"]:
            contextos.append("cozinha")
        elif classes_presentes & CATEGORIAS["ambiente_externo"]:
            contextos.append("área externa")

        descricao = "Cena: " + ", ".join(partes) if partes else "Cena vazia"
        if contextos:
            descricao += f" | Ambiente: {', '.join(contextos)}"

        return descricao

    def nome_pt(self, nome_en: str) -> str:
        return NOMES_PT.get(nome_en, nome_en)
