# Données

## Sources

`capeco data` télécharge des séries publiques :

| Série | Source | Historique utilisé | Usage |
|---|---|---|---|
| Courbe des taux AAA de la zone euro, paramètres de Svensson | BCE | septembre 2004 à novembre 2026 | courbe sans risque, facteurs de taux |
| EURO STOXX 50, moyenne mensuelle | BCE | depuis 1987 | actions, ajustement symétrique |
| Taux des emprunts d'État à dix ans, France et Allemagne | BCE | depuis 1999 | risque souverain |
| Taux de change euro-dollar | BCE | depuis 1999 | change |
| Écarts de taux Moody's BAA et AAA avec l'État américain | FRED | depuis 1987 | marges de crédit |
| Prix des logements de la zone euro | Eurostat, `prc_hpi_q` | trimestriel | volatilité de l'immobilier |
| Triangles RC automobile et RC générale, 1998-2007 | Casualty Actuarial Society | dix survenances | risques de primes et de réserves |

Le fichier `data/reference/lee_carter_fr.csv` contient les paramètres d'un modèle de Lee-Carter estimé sur la population française (données Eurostat). Il vient du projet [mortalite-longevite-ml](https://github.com/koussailamedjoudj26/mortalite-longevite-ml).

## L'assureur fictif

| Actif, M€ | | Passif, M€ | |
|---|---|---|---|
| État français | 1 420 | Rentes viagères | 978 |
| Autres États | 480 | Épargne à taux garanti | 839 |
| Entreprises AA, A et BBB | 1 410 | Temporaires décès | -51 |
| Actions | 380 | Sinistres non-vie, bruts | 1 388 |
| Immobilier | 300 | Marge de risque | 116 |
| Dépôts et créances | 380 | Autres dettes et impôts différés | 250 |
| | | **Fonds propres** | **851** |

La valeur des temporaires décès est négative : les primes futures dépassent les prestations attendues.

Les proportions sont choisies pour réunir tous les modules de risque dans un seul bilan. Elles ne décrivent aucune société réelle.

## Points d'attention

- **Courbe des taux.** La courbe réglementaire de l'EIOPA repose sur des swaps. Celle de la BCE, fondée sur des obligations d'État, en est proche sans être identique.
- **Ajustement symétrique.** Il est calculé sur les moyennes mensuelles de l'EURO STOXX 50, et non sur le panier officiel d'indices.
- **Marges de crédit.** Aucune longue série européenne n'est en accès libre. Les séries américaines servent d'approximation.
- **Immobilier.** L'indice porte sur les logements et réagit avec retard. La volatilité corrigée du lissage est de 4,4 %. La valeur retenue, 8 %, et les corrélations sont fixées par jugement.
- **Triangles.** Les données viennent d'assureurs américains : 96 en RC automobile et 88 en RC générale.
- **Fenêtres recouvrantes.** Les variations annuelles sont observées chaque mois. 255 fenêtres équivalent à une vingtaine d'observations indépendantes.
