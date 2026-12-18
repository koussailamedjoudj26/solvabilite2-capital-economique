# Solvabilité II : formule standard et modèle interne

Calcul du capital requis d'un assureur fictif, vie et non-vie, par deux approches : la formule standard de Solvabilité II et un modèle interne par simulation. Le modèle réévalue tout le bilan dans 200 000 scénarios, avec des lois calibrées sur des données publiques et une copule de Student.

L'assureur est fictif : les montants illustrent la méthode. Le bilan est évalué au 30 novembre 2026.

## Résultats

| En millions d'euros | Formule standard | Règles de 2027 | Modèle interne |
|---|---|---|---|
| Capital avant risque opérationnel et impôt | 622 | 630 | **453** |
| SCR | 582 | 589 | 413 |
| Fonds propres | 851 | 890 | 851 |
| Ratio de couverture | **146 %** | **151 %** | 206 % |

L'intervalle à 95 % du capital simulé est [449 ; 458]. Il ne mesure que l'erreur de simulation.

1. **Le modèle interne demande 27 % de capital en moins.** L'écart vient surtout des dépendances (-120 M€), puis des lois propres à chaque risque (-85 M€). Une partie des dépendances est fixée par jugement : ce résultat ne suffirait pas à justifier une baisse de capital.
2. **La formule standard ignore le risque souverain.** Elle n'exige aucun capital pour la dette des États européens. Le modèle mesure 89 M€ sur la dette française, dont l'écart de taux avec l'Allemagne a atteint 1,5 point en novembre 2026.
3. **Deux tiers du capital viennent de trois risques.** Dans les scénarios proches du capital, les actions, les réserves non-vie et les marges de crédit des entreprises pèsent respectivement 115, 101 et 82 M€.
4. **La crise de 2008 dépasserait le capital de marché du modèle.** Rejouée sur le bilan actuel, elle coûterait 376 M€, pour un capital de 316 M€ hors immobilier.

![Des capitaux isolés très différents](reports/figures/comparison.png)

![De la formule standard au modèle interne](reports/figures/bridge.png)

## Le passé rejoué

Les variations observées sur 255 périodes de douze mois, de 2005 à 2026, sont appliquées au bilan actuel. Ce contrôle n'utilise ni loi ni copule. Quatre périodes dépassent le capital de marché, toutes liées à la crise de 2008. Le quantile à 95 % du modèle est dépassé dans 6,7 % des cas, pour 5 % attendus.

![Pertes du bilan actuel si le passé se reproduisait](reports/figures/replay.png)

## Copules et dépendances

| Dépendance entre risques | VaR 99,5 %, M€ | TVaR 99 %, M€ |
|---|---|---|
| Indépendance | 299 | 323 |
| Copule gaussienne | 451 | 478 |
| **Copule de Student sur les marchés** | **453** | **483** |
| Copule de Student sur tous les risques | 471 | 505 |
| Comonotonie | 1 052 | 1 106 |

Négliger les corrélations réduirait le capital d'un tiers. En revanche, le choix entre copule gaussienne et copule de Student compte peu : les données ne les départagent pas nettement, et les queues épaisses viennent surtout des lois marginales.

![Capital isolé et contribution de chaque risque](reports/figures/allocation.png)

## Révision de Solvabilité II

Le règlement délégué (UE) 2026/269 s'applique à partir du 30 janvier 2027. Pour cet assureur, la marge de risque baisse de 116 à 77 M€, ce qui fait plus que compenser les chocs de taux renforcés : le capital pour risque de taux passe de 55 à 83 M€.

![Chocs de taux avant et après la révision](reports/figures/rate_shocks.png)

## Installation

Python 3.11 ou supérieur.

```bash
git clone https://github.com/koussailamedjoudj26/solvabilite2-capital-economique.git
cd solvabilite2-capital-economique
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[app,dev]"
```

## Utilisation

Préparer les données, puis calculer la formule standard :

```bash
capeco data
capeco standard
capeco standard --regime review    # règles de 2027
```

Reproduire l'étude, en dix minutes environ :

```bash
capeco evaluate      # tableaux et figures de reports/
```

Lancer l'application, qui recalcule les deux capitaux quand on modifie les placements, la réassurance ou la copule :

```bash
streamlit run app/streamlit_app.py
```

Le bilan, la réassurance et les hypothèses sont dans `config/default.yaml`.

## Organisation

```
├── app/                     application Streamlit
├── config/                  bilan de l'assureur et paramètres
├── data/reference/          paramètres de mortalité
├── docs/                    données et méthodologie
├── reports/                 figures, tableaux et indicateurs
├── src/capeco/
│   ├── data.py              téléchargement et préparation
│   ├── curves.py            courbes de taux, extrapolation et chocs
│   ├── life.py              rentes, temporaires décès et épargne
│   ├── portfolio.py         bilan de l'assureur
│   ├── reinsurance.py       programme de réassurance
│   ├── standard_formula.py  formule standard, règles actuelles et révisées
│   ├── reserving.py         risque de réserve à un an
│   ├── calibration.py       lois marginales, facteurs de taux et copule
│   ├── internal_model.py    simulation et passé rejoué
│   ├── capital.py           VaR, TVaR et allocation
│   ├── evaluation.py        étude complète
│   ├── plots.py             figures
│   └── cli.py               ligne de commande
└── tests/                   tests unitaires
```

## Documentation

- [Données](docs/donnees.md) : sources, assureur fictif, points d'attention
- [Méthodologie](docs/methodologie.md) : formule standard, calibration, simulation, sensibilités et limites

## Tests

```bash
pytest
ruff check .
```

Les tests vérifient notamment que le risque de réserve à un an retrouve l'exemple publié par Merz et Wüthrich, que la courbe extrapolée passe par les taux observés et converge vers le taux ultime, et que l'allocation redonne le capital total.

## Licence

Code sous licence [MIT](LICENSE). Données : Banque centrale européenne, Eurostat, Réserve fédérale de Saint-Louis (FRED) et Casualty Actuarial Society. Elles ne sont pas redistribuées dans ce dépôt.

Koussaila Medjoudj
