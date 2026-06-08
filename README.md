# AgroGeo Solo IA — MVP

Aplicativo em Python/Streamlit para análise geoestatística de solo por talhão.

## O que faz

1. Recebe o shapefile do talhão compactado em `.zip`.
2. Recebe Excel com coordenadas e atributos de análise de solo.
3. Opcionalmente recebe outro Excel de análise de solo e une por uma coluna comum.
4. Remove outliers por MAD robusto, IQR ou Z-score.
5. Compara métodos por validação cruzada:
   - IDW
   - RBF
   - Krigagem ordinária com variogramas linear, power, gaussian, spherical e exponential
6. Escolhe o método com menor RMSE.
7. Gera mapa interpolado dentro do polígono do talhão.
8. Exporta pontos limpos, ranking de métodos e GeoTIFF do mapa.

## Como instalar

Crie um ambiente virtual e instale as dependências:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Como rodar

```bash
streamlit run app.py
```

## Formato recomendado do Excel

O Excel deve ter pelo menos:

| ponto | x | y | pH | P | K | Ca | Mg | MO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P01 | 350000 | 7900000 | 5.4 | 12.0 | 0.20 | 2.1 | 0.8 | 24 |

- `x` e `y` devem estar no mesmo sistema de coordenadas informado no app.
- Para latitude/longitude, use EPSG:4326.
- Para UTM/SIRGAS, exemplos comuns no Brasil:
  - EPSG:31982 = SIRGAS 2000 / UTM 22S
  - EPSG:31983 = SIRGAS 2000 / UTM 23S

## Observações agronômicas importantes

- A escolha do método é feita por menor erro de validação cruzada, não por preferência fixa.
- Krigagem não é sempre superior. Ela depende de quantidade de pontos, distribuição espacial e ajuste do variograma.
- Com poucos pontos, o mapa deve ser tratado como aproximação exploratória.
- Para recomendação de taxa variável, o próximo passo é transformar o mapa interpolado em zonas de manejo e regras de dose por atributo.
