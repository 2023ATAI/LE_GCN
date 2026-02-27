## Hyperparameter Tuning

To achieve optimal model performance across different datasets, hyperparameter tuning is strongly recommended. In particular, the hidden layer dimensions and batch size can significantly affect the model's predictive capability and generalization performance.

The following hyperparameters can be adjusted:
* **Hidden layer size** of the GCN module
* **Hidden layer size** of the LSTM/GRU module
* **Batch size**

These parameters should be tuned according to the characteristics and scale of the target dataset. 

Based on our experimental experience, the following combinations provide reliable performance and can be used as reference configurations:

| GCN Hidden Size | LSTM/GRU Hidden Size | Batch Size |
| :--- | :--- | :--- |
| 8 | 32 | 128 |
| 16 | 64 | 128 |
| 32 | 64 | 128 |
| 64 | 128 | 256 |

Users are encouraged to further fine-tune these parameters depending on data availability, computational resources, and task complexity.

**In general:**
* **Smaller hidden sizes** may reduce overfitting and computational cost when training data is limited.
* **Larger hidden sizes** may improve model capacity when sufficient training data is available.