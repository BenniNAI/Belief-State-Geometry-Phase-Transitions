# Noisy process learning

Girish and I have been looking at [Transformers learn factored representations](https://arxiv.org/abs/2602.02385), and trying to dissect the learning process.
The idea of looking at log beliefs and stagewise learning by Simon motivated us to look at them too, in order to understand the different phases in the learning process.
We wanted to share some of our results and ideas to see what people think about this.

## General Terms and Definitions
Our general setup consists of 2 or more GHMMs (chosen among Bloch walk and Mess3) which each produce a sub-token, then these are combined into one token which the model sees (without knowing the product structure). Once a token has been generated, there is a chance $$\varepsilon$$ that this token is replaced by a random *other* token.

We consider the following theoretical reference predictors:
1. Bayes: The optimal, fully Bayesian predictor based on perfect knowledge of the generating GHMM, i.e. it uses the matrices $$T^{(x)}$$ to update its beliefs.
2. factored: it also updates belief states using $$T^{(x)}$$, but afterwards projects onto the product belief subspace, and then updates with $$T^{(y)}$$ again on the next token $$y$$.
3. projected: In contrast, this model also projects onto the product subspace, but still uses the Bayesian belief for its updates on the next token, instead of the projected one.
4. Unigram: This model guesses purely based on a token's frequency under the generating process, ignoring context.
5. Uniform: This model guesses uniformly across the vocabulary.
6. Last_token: This model guesses optimally given only the last token as context.

All steps are 5000 batch size, length 8 sequences.
## Phases of learning
### The First Phase: Models learn Unigram
In most training runs, the model learns to predict roughly like unigram, in the range of 20 - 1000 steps ($$\varepsilon=0.02$$ begins and ends earlier, 5 $$\times$$ Mess3 later). The length and stability of this regime depends strongly on the number of factors, the value of $$\varepsilon$$, and on the chosen models (Mess3 vs. Bloch walk).
They show up as plateaus in KL(bayes‖model), at the height KL(bayes‖unigram). The plateau is not consistently present in KL(unigram|model).

![Excess loss, all runs](5-factor/grids/loss.png)

![KL to the reference predictors, all runs](5-factor/grids/refs.png)

To distinguish this from uniform, we ran 3 short runs with weighted/non-uniform noise tokens, and the models did not seem to care about the uniform predictor at all. These are the last 3 panels.

Note that unigram and uniform coincide for uniform noise, since Mess3 and Bloch walks are uniform in their token frequencies.

### Looking at log-beliefs
Doing what Simon did, we looked at the log-beliefs (or rather the log of the belief of Mess3 hidden states and Bloch walks' next sub-token probabilities) and fitted each individual component (i.e. order-1 for each factor, order-2 for each type of pair of factors). This decomposition is an orthogonal decomposition of the log-beliefs. See final layer R^2:

![Log-linear probes, all runs](5-factor/grids/loglinear_probes.png)

Since this was after the training runs were finished, the resolution is much lower, evaluated only on weight checkpoints.

We can see in the left diagram for each 5-factor run that indeed, the order-1 is learned roughly when the model leaves the unigram phase, and the order-2 is learned later.
Additionally, the Bloch terms are usually learned first, in both order-1 (in the sense that the Bloch walks start the steep ascent earlier, but sometimes flatten out at a lower value.) and order-2 (Bloch-Bloch, then Bloch-Mess3, then Mess3-Mess3).

Again, this is less direct for the runs with 2 or 3 factors, and we will see why in the next section.


### The Second Phase: Models (may) learn last_token
When the size of the vocabulary is smaller than the model's width, the embedding carries all of the information which the last token provides about the order-1 log-belief coordinates in the composition, *even before any training*:

![Order 1 from the last token](5-factor/order1_tokens.png)

Here, the blue dots are the best possible order-1 predictions based on the last token alone, R^2 is computed against the order-1 of the Bayes predictor (full context), and the small vocabulary models meet it precisely after embedding (crosses), but lose some of that information throughout its forward pass (diamonds).

In contrast, the models learning to predict larger vocabularies have to learn order-1, and you can see in the previous section's diagram that this happens in the "a few hundred to a few thousand steps" regime (although there it is at final layer, rather than embedding).

This is likewise true for the order-2 terms, giving Mess3-Bloch a head start in 1M+2B, which is why its R^2 is larger in last section's diagram:

![Order 2 from the last token](5-factor/order2_tokens.png)

Our guess is that because of this there is a distinct last_token phase for the 2-factor runs, i.e. where KL(Bayes|model) is qualitatively close and constant near KL(Bayes|last_token), or at least KL(last_token|model) is significantly smaller than KL(Bayes|model).
In this setting, KL(last_token|model) bottoms out around $$0.4–1.8$$ in $$10^{-3}$$ nats/token in every case.
In order to see a plateau of KL(Bayes|model) around KL(Bayes|last_token), the latter needs to be significantly larger than $$10^{-3}$$ nats/token.
This happens for low $$\varepsilon$$, since in that case the noise doesn't drown out the information from previous tokens, giving Bayes a bigger advantage over last_token than in the high-noise context.
In those cases, R^2 of the order-1 log beliefs seems to stagnate partially within this plateau, as you can see in the last section's diagram (although it is very rough due to the sparse weight checkpoints).

The phase ends when order-1 goes past that level. It climbs toward 0.99, which requires older tokens, and the output moves away from last_token toward Bayes.

### Phases 2.5 and 3: Factored vs. Bayes
As KL(last_token|model) rises, KL(factored|model) overtakes to be lowest among our reference predictors in most runs.
Unlike the previous 2 phases, it never shows up as a plateau where the model is closer to factored than to Bayes.

For the 5-factor run at $$\varepsilon=0.5$$, this phase lasts roughly until the total order-2 R^2 passes 0.5.

Once the model has learned order-2 interactions (those that are relevant for the loss; in 3M+2B at $$\varepsilon=0.02$$ the Mess3-Mess3 interactions are negligible against KL(Bayes|factored)), KL is smallest against Bayes.
For the 3M and 5M runs, KL(Bayes|factored) is still far below the model's remaining error, and factored stays ahead of Bayes, or the two switch back and forth.
Naturally, both the extent to which factored is ahead as well as Bayes retaking the lead depends on $$\varepsilon$$. It is bigger/faster for larger values, and the lead is smaller and stays longer for small values. 
For the 2B runs, $$\beta$$ matters similarly, and 4 runs with smaller $$\beta$$ skip this phase (i.e. Bayes comes ahead of factored in the last_token phase).


## PCA analysis

![PCA geometry over training, 3 Mess3 + 2 Bloch, eps 0.5](5-factor/0.5/pca_geometry.gif)

In this gif, you can see the three or four phases. As discussed, the last_token phase is not a KL-plateau, but the model briefly predicts more like last_token than anything else.
On the left side, there are the geometric probes, both the regressed (middle column) and the vary-one (right column) versions, per factor.
As expected, the vary-one is deformed once the model learns higher-order interactions, i.e. moves away from factored towards Bayes.

![Cumulative explained variance over training, all runs](5-factor/grids/pca_cev_grid.gif)

Interestingly, the 2 Bloch runs never compress to the factored dimension. With more Bloch factors they do: 3 Bloch gets closer, and 4 and 5 Bloch stay at it for a while (8 and 10 dimensions) before rising again. In contrast, the runs containing only Mess3 factors get very close to the exact curve.

We also analysed how the PCs relate to the log-belief order (theory, for 3Mess3+2Bloch):
![Log-linear orders, 3 Mess3 + 2 Bloch](5-factor/loglinear.png)
This presents a fairly clear hierarchy between the orders, meaning that almost all of the order-1 directions carry more weight than all of the order-2 directions (in variance of the log belief), although this hierarchy is weakened as $$\varepsilon$$ increases (at $$\varepsilon=0.1$$, some of the order-3 directions are more important than some order-2 ones, and at $$\varepsilon=0.5$$ some order-2 ones are ahead of order-1 ones).

For the 2B runs:
![Log-linear orders, 2 Bloch, eps 0.2](5-factor/gap/loglinear.png)

![Log-linear orders, 2 Bloch, eps 0.5](5-factor/beta_eps0.5/loglinear.png)
Similar hierarchies exist, similarly dependent on $$\varepsilon$$.
The product of true marginals (perfect order-1 prediction, up to $$<7\%$$ noise correction) falls as $$\beta$$ rises.

For 3 to 5 Bloch factors:
![Log-linear orders, 3 to 5 Bloch, eps 0.5](5-factor/bloch_count/loglinear.png)
The first PCs are again purely order-1, two per factor (6, 8 and 10 PCs). The third order-1 direction of each factor carries so little variance that it is mixed in with the order-2 directions. Order 3 only starts after about 90% of the order-2 directions.
The KL of the product of true marginals grows in proportion to the number of factor pairs, at about $$4 \cdot 10^{-5}$$ nats/token per pair.

## How it learns
ToDo:
- cross-factor influence
    - g
    - corr1
- Anything else?
- 