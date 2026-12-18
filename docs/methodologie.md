# Méthodologie

## Bilan et courbe des taux

Tous les engagements sont évalués par leurs flux futurs moyens, actualisés au taux sans risque.

Jusqu'à 20 ans, la courbe est celle du marché. Au-delà, elle est prolongée par la méthode de **Smith-Wilson** vers le taux ultime de 3,30 %. La vitesse de convergence est la plus faible qui amène le taux à terme à un point de base du taux ultime à 60 ans. Avec les règles de 2027, la méthode d'extrapolation alternative du règlement révisé est utilisée. Simplification : elle part du seul taux à terme de 15 à 20 ans.

La mortalité suit le modèle de Lee-Carter, lu le long de chaque génération.

## Formule standard

Les chocs et les corrélations sont ceux du règlement délégué (UE) 2015/35 modifié, et de sa révision par le règlement (UE) 2026/269.

| Module | Capital, M€ | Méthode |
|---|---|---|
| Marché | 321 | taux, actions, immobilier, marges de crédit, change |
| Contrepartie | 27 | banques et réassureurs (type 1), créances (type 2) |
| Vie | 102 | mortalité, longévité, frais, rachats, catastrophe |
| Non-vie | 416 | primes et réserves, catastrophes |
| **Capital de base** | **622** | agrégation par corrélation |
| Risque opérationnel | +50 | article 204 |
| Absorption par les impôts | -90 | limitée aux impôts différés passifs |
| **SCR** | **582** | |

La marge de risque projette les capitaux futurs au rythme des engagements, risque de marché exclu.

**Simplifications**

- Catastrophes naturelles : le portefeuille a la même répartition géographique que le marché français. Le facteur national est donc appliqué à la somme assurée totale.
- Le risque de concentration et le risque de rachat non-vie sont supposés nuls.

## Modèle interne : lois marginales

Les risques de marché sont mesurés par leurs variations sur douze mois.

| Facteur | Degrés de liberté | Quantile à 99,5 % |
|---|---|---|
| Actions | 10,8 | -42 % |
| Marge des entreprises BBB | 3,0 | +2,4 points |
| Écart France-Allemagne | 3,0 | +0,8 point |
| Dollar | loi normale | -21 % |
| Immobilier (jugement) | loi normale | -19 % |

- **Taux.** Trois composantes principales résument plus de 99 % des mouvements de la courbe.
- **Lois de Student.** Les degrés de liberté sont estimés par maximum de vraisemblance, avec un minimum de 3. L'échelle retrouve l'écart-type historique. La vraisemblance seule privilégie le centre de la distribution et sous-estime les crises.
- **Moyenne nulle.** Aucun rendement attendu n'est pris en compte.

**Réserves.** La formule de **Merz et Wüthrich** donne l'incertitude à un an de chaque triangle. Une régression sur la taille donne ensuite la volatilité d'un assureur comparable au nôtre. Elle est combinée au paramètre réglementaire avec un poids de 74 %, qui est la crédibilité prévue par l'annexe XVII pour dix années de données.

| Écart-type | Règlement | Estimé | Retenu |
|---|---|---|---|
| RC automobile, primes | 8,0 % | 5,0 % | 5,8 % |
| RC automobile, réserves | 9,0 % | 2,9 % | 4,5 % |
| RC générale, primes | 11,2 % | 10,7 % | 10,8 % |
| RC générale, réserves | 11,0 % | 12,1 % | 11,8 % |

Les deux autres branches gardent les paramètres du règlement.

**Catastrophes.** Le nombre d'événements suit une loi de Poisson et leur coût une loi de Pareto, réglées sur deux périodes de retour. Un événement est plafonné à 1 % des sommes assurées. Sans plafond, quelques scénarios dépassent dix milliards d'euros et rendent la TVaR instable.

**Vie.** La tendance de mortalité suit la révision à un an d'un modèle de Lee-Carter. Le niveau, les rachats, les frais et la pandémie relèvent du jugement.

## Modèle interne : dépendances

- **Marché** : corrélations déduites du tau de Kendall. Les facteurs suivent une copule de Student à 15 degrés de liberté. La vraisemblance est presque plate : la dépendance extrême est mal identifiée.
- **Non-vie** : corrélations entre branches de l'annexe IV.
- **Entre familles de risques** : jugement. Une hausse des taux s'accompagne de rachats, de frais et de réserves plus élevés.

## Simulation et mesures

Chaque scénario réévalue tous les actifs et tous les engagements, réassurance comprise. La perte totale tient donc compte des interactions entre risques.

- **VaR à 99,5 %** : capital réglementaire. Son intervalle de confiance repose sur les statistiques d'ordre.
- **TVaR à 99 %** : perte moyenne des 1 % pires scénarios.
- **Allocation d'Euler** : contribution moyenne de chaque risque dans les scénarios proches du capital.

Le scénario moyen au niveau du capital ressemble à une crise financière : actions en baisse de 29 %, immobilier de 9 %, marges BBB en hausse de 1,5 point.

Le SCR du modèle interne reprend le risque opérationnel et l'ajustement d'impôt de la formule standard. Les fonds propres et la marge de risque sont les mêmes dans les deux approches.

## De la formule standard au modèle interne

| Étape | M€ |
|---|---|
| Formule standard, avant risque opérationnel et impôt | 622 |
| Capitaux isolés du modèle, matrices réglementaires | -85 |
| Ajout du risque souverain | +37 |
| Dépendances simulées | -120 |
| **Modèle interne** | **453** |

## Sensibilités

| Hypothèse | Capital, M€ | Écart |
|---|---|---|
| Primes et réserves : écarts-types réglementaires | 502 | +10,8 % |
| Marges souveraines : volatilité doublée | 492 | +8,5 % |
| Tempête : perte bicentennale doublée | 471 | +3,9 % |
| Immobilier : volatilité de 12 % | 466 | +2,7 % |
| Immobilier : volatilité estimée sur l'indice | 442 | -2,5 % |
| Corrélation entre taux et réserves nulle | 447 | -1,3 % |
| Copule de marché à 5 degrés de liberté | 456 | +0,5 % |
| Mortalité : incertitude de niveau doublée | 456 | +0,5 % |

Les écarts inférieurs à 1 % sont du même ordre que l'erreur de simulation.

## Effet de la révision de 2027

| Changement, cumulé | SCR, M€ | Marge de risque, M€ | Ratio |
|---|---|---|---|
| Règles actuelles | 582 | 116 | 146 % |
| Corrélation entre taux et marges, corridor des actions | 582 | 116 | 146 % |
| Périls naturels | 585 | 116 | 146 % |
| Marge de risque | 585 | 77 | 152 % |
| Chocs de taux et extrapolation | 589 | 77 | 151 % |

La nouvelle corrélation ne joue que si la baisse des taux est le scénario le plus défavorable, et le corridor élargi que si l'ajustement symétrique dépasse 10 points. Aucun des deux cas ne se présente ici. Les autres mesures de la révision ne sont pas modélisées.

## Limites

- Les chocs sont instantanés : le portefeuille ne vieillit pas pendant l'année.
- L'épargne ne comprend pas de participation aux bénéfices. Un fonds en euros demanderait un modèle actif-passif stochastique.
- Les défauts et les changements de note des obligations ne sont pas simulés.
- Vingt ans d'historique ne suffisent pas à vérifier un événement bicentennal. Le passé rejoué montre que la crise de 2008 dépasse le capital de marché du modèle.
- Le risque de mortalité à un an ne couvre pas tout le risque de longévité, d'où un capital bien inférieur au choc réglementaire.
- Un modèle interne réel doit être approuvé par le superviseur, après des tests de validation et d'utilisation.

## Références

- Règlement délégué (UE) 2015/35 de la Commission, modifié notamment par le règlement délégué (UE) 2019/981.
- Règlement délégué (UE) 2026/269 de la Commission.
- Directive 2009/138/CE, dite Solvabilité II, et directive (UE) 2025/2.
- Merz, M. et Wüthrich, M. (2008). Modelling the claims development result for solvency purposes. *CAS E-Forum*.
- Mack, T. (1993). Distribution-free calculation of the standard error of chain ladder reserve estimates. *ASTIN Bulletin*.
- Smith, A. et Wilson, T. (2001). Fitting yield curves with long term constraints. Bacon & Woodrow.
- McNeil, A., Frey, R. et Embrechts, P. (2015). *Quantitative Risk Management*. Princeton University Press.
- Daul, S., De Giorgi, E., Lindskog, F. et McNeil, A. (2003). The grouped t-copula with an application to credit risk. *Risk*.
- Tasche, D. (1999). Risk contributions and performance measurement.
- Geltner, D. (1993). Estimating market values from appraised values without assuming an efficient market. *Journal of Real Estate Research*.
