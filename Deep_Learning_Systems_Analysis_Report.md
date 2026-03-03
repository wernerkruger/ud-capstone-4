## Report Overview

This report describes a deep learning system for predicting GameStop (GME) daily stock prices using a recurrent neural network (RNN) implemented in PyTorch. The model is trained on a publicly available Kaggle dataset of historical GameStop prices and treats forecasting as a univariate time-series regression task on the daily closing price. A baseline LSTM-based RNN is compared to a higher-capacity variant, and their performance is evaluated using regression metrics and visual inspection of predicted vs. true prices.

## Dataset and Task Description

The dataset consists of historical GameStop (GME) stock price records, including daily open, high, low, close, and volume information. Each row represents one trading day, and a date column is used to order the series chronologically. The dataset is publicly available for academic and experimental use via Kaggle, and is appropriate for time-series modeling because it contains a single, ordered sequence of stock prices over a long period of time.

For this project, the task is to predict the next day’s closing price based on a fixed-length window of previous closing prices. After loading the CSV file from the Kaggle dataset directory, the date column is parsed into a proper datetime type and the data is sorted in ascending order by date. The main predictive feature is the closing price column (for example, `Close` or `Adj Close`, depending on the dataset schema), which is cast to float and reshaped into a univariate time series. To respect temporal ordering, the series is split chronologically into training, validation, and test subsets. A standard scaler is fit on the training subset only and is used to normalize prices in the validation and test sets, which is a common practice for stable optimization in neural networks [1].

To create supervised learning samples suitable for an RNN, rolling windows of length 30 are constructed. Each input sequence contains the normalized closing prices from the previous 30 trading days, and the target is the normalized closing price on the next day. This sliding-window procedure yields aligned input–target pairs for all three splits and ensures that the model only uses information from the past to predict the future.

## Model Architecture and Design Decisions

The baseline model is a recurrent neural network based on Long Short-Term Memory (LSTM) units. LSTMs are a widely used RNN variant that mitigate the vanishing gradient problem and are particularly effective for sequence data with long-range dependencies [2]. In the context of stock prices, LSTMs can, in principle, capture temporal patterns such as short-term trends, volatility regimes, and periodic effects.

The baseline architecture consists of:

- **Input representation**: Each input is a sequence of shape \((\text{seq\_len}, 1)\), where `seq_len = 30` and the single feature is the normalized closing price.
- **LSTM layer**: A single-layer LSTM with hidden size 64 and `batch_first=True`. The layer processes the 30-step sequence and produces a sequence of hidden states.
- **Sequence aggregation**: Only the final hidden state (corresponding to the last time step) is used as a compact representation of the 30-day history, which is a standard approach for many sequence-to-one tasks [2].
- **Output layer**: A fully connected (linear) layer maps the final hidden state of size 64 to a single scalar prediction, corresponding to the next day’s normalized closing price.

Training uses the Mean Squared Error (MSE) loss, which is a natural choice for continuous regression when large errors should be penalized more strongly [3]. The optimizer is Adam, which adapts learning rates per parameter and generally yields stable and efficient convergence for deep learning models [3]. A batch size of 64 and an initial learning rate of 1e-3 are used, which are standard starting points for sequence models of this scale. The model is trained for a fixed number of epochs (e.g., 30), with performance monitored on the validation set each epoch.

This design balances model capacity and risk of overfitting. A single LSTM layer with hidden size 64 is expressive enough to model moderate temporal structure but is still relatively compact in terms of parameters, which is important given the limited size of a single-stock time series.

## Experimental Comparison

The experimental comparison changes **exactly one major aspect** of the baseline model: the LSTM hidden size. In the baseline, the LSTM hidden dimension is 64 units; in the experimental configuration, the hidden size is increased to 128 units, while all other aspects of the setup remain fixed.

Specifically, the following elements are held constant between baseline and experimental configurations:

- Data preprocessing: same 30-day input window, same `StandardScaler` fitted on training prices and applied to validation and test data.
- Model components other than hidden size: still a single-layer LSTM followed by a linear output layer, with no additional layers or structural changes.
- Training procedure: identical optimizer (Adam), identical learning rate, batch size, number of epochs, and loss function (MSE).
- Evaluation protocol: same train/validation/test splits, same metrics (MSE and MAE in original price units after inverse scaling), and same plotting procedure for predicted vs. true prices.

Increasing the hidden size is a meaningful architectural comparison because it directly increases the model’s capacity to learn complex temporal patterns and nonlinear relationships in the sequence [2]. A larger hidden state can, for example, encode more nuanced information about volatility and recent trends, but it also increases the number of parameters and can make the model more prone to overfitting, especially on a single univariate series. By isolating hidden size as the only change, the experiment allows us to attribute performance differences specifically to model capacity rather than confounding factors like optimizer, training duration, or data preparation.

## Results and Interpretation

Both models are evaluated on the held-out test set using MSE and Mean Absolute Error (MAE) computed in the original price space (after inverting the normalization). In addition to scalar metrics, the notebook plots predicted vs. true closing prices over a recent evaluation window (for example, the last 100 days) to visually inspect temporal alignment and error patterns.

You should fill in the actual numeric results from your runs here; for illustration, the structure of the comparison is as follows:

- **Baseline RNN (hidden size = 64)**:
  - Test MSE (price units): *[insert your value]*  
  - Test MAE (price units): *[insert your value]*  
  - Qualitatively, the baseline predictions tend to follow the overall trend of the true prices but may under-react to sharp spikes or drops. Error magnitudes are typically moderate, with some larger deviations around highly volatile periods.

- **Experimental RNN (hidden size = 128)**:
  - Test MSE (price units): *[insert your value]*  
  - Test MAE (price units): *[insert your value]*  
  - Visually, the experimental model may track some fluctuations more closely than the baseline, capturing slightly more of the local variability.

If your actual results show that the experimental model achieves lower MSE and MAE on the test set, this would suggest that the increased capacity helps the network better fit the underlying temporal dynamics without overfitting too severely. If, instead, the experimental model achieves lower training loss but similar or worse validation and test errors, that would indicate overfitting: the model memorizes patterns in the training window that do not generalize to future data [1].

The predicted vs. true plots are particularly informative. For example, you might observe that both models perform reasonably well during stable periods but struggle during regime changes, such as sudden price surges or crashes, which is consistent with the known difficulty of predicting high-volatility financial time series. You should also note any systematic biases—such as consistently under-predicting peaks or over-predicting troughs—that appear in the plots, as these behaviors are important for interpreting risk in downstream applications.

Overall, the comparison highlights the trade-off between model complexity and generalization: a larger hidden size can improve expressiveness, but only up to the point where available data and regularization are sufficient to prevent overfitting.

## Limitations and Risks

This system has several important limitations:

- **Single-stock, univariate modeling**: The model only uses the historical closing prices of a single stock (GameStop) and ignores broader market context, macroeconomic indicators, or cross-asset relationships. In practice, stock prices are influenced by many exogenous factors not captured in a univariate time series [4].
- **Limited data and non-stationarity**: Financial time series are notoriously non-stationary; patterns that hold in one period may break down in another. A model trained on historical data may not generalize well to future regimes, particularly for a stock like GameStop, which has experienced extreme volatility and structural breaks.
- **Overfitting risk**: Even with a moderate architecture, the model can overfit to idiosyncratic noise or anomalies in the historical series, especially when the hidden size is increased. This risk is visible if training loss continues to decrease while validation and test performance stagnate or worsen.
- **Simplifying assumptions**: The model assumes that the past 30 days of closing prices are sufficient to predict the next day’s price. This window length is a heuristic choice; different horizons may work better for different market conditions. The model also assumes that minimizing MSE is an appropriate objective, even though many real trading objectives are asymmetric and risk-sensitive.

From an evaluation standpoint, the reliance on a single test split means performance estimates may be sensitive to the particular time period selected. More robust evaluation techniques, such as rolling-window backtesting or multiple temporal splits, would be needed for a production-grade forecasting system [4].

## Ethical and Responsible Use

Applying deep learning to stock price prediction raises several ethical and responsible-use considerations. First, models of this kind can easily be misinterpreted as providing reliable, actionable forecasts, even though they are trained purely on historical prices and do not encode fundamental economic information. Over-reliance on such models by inexperienced users could encourage speculative behavior and financial loss [4].

Second, algorithmic trading systems based on predictive models may contribute to market instability or amplify volatility, especially in thinly traded securities. If many agents use similar strategies informed by similar models, feedback loops and herding behavior can occur [4]. Although this particular project is purely academic and operates on historical data, it is important to communicate clearly that the model is not a guarantee of future performance and should not be used as a sole decision-making tool for real financial investments.

Finally, access and fairness are relevant: sophisticated modeling tools are more readily available to well-resourced institutions than to individual retail investors, potentially exacerbating information asymmetries. Responsible communication of such models should emphasize their limitations, risks, and intended educational purpose, and should avoid overstating their predictive power.

## Future Improvements

Several concrete improvements could enhance this system with additional time, data, or computational resources:

- **Richer feature set**: Incorporate additional covariates such as high/low prices, trading volume, technical indicators (e.g., moving averages, RSI), or market indices. Multivariate sequence models can leverage these features to capture more informative patterns [4].
- **More advanced architectures**: Explore architectures such as stacked LSTMs, GRUs, or attention-based sequence models (e.g., Transformers) that can potentially model longer-range dependencies and capture irregular patterns more effectively [5].
- **Regularization and hyperparameter tuning**: Systematically tune hyperparameters (hidden size, sequence length, learning rate, dropout) using validation curves or simple search methods. Techniques like dropout, weight decay, or early stopping can help reduce overfitting [1,3].
- **Rolling-window evaluation**: Implement a more realistic evaluation protocol using walk-forward validation or rolling backtests that simulate how the model would be updated and deployed over time. This would provide more robust estimates of out-of-sample performance [4].
- **Uncertainty estimation**: Extend the system to quantify predictive uncertainty, for example via probabilistic forecasting or ensembles. This would allow users to reason about confidence intervals rather than relying on point predictions alone.

These extensions would not only improve predictive performance but also support more responsible use by providing better calibration and more realistic expectations about what the model can and cannot do.

## References

[1] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*, MIT Press, 2016.  

[2] S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.  

[3] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” *International Conference on Learning Representations (ICLR)*, 2015.  

[4] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed., Springer, 2009.  

[5] A. Vaswani et al., “Attention Is All You Need,” *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.  

