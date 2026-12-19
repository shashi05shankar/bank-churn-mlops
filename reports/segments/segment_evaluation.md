## 1. Overall, same 2000 test customers

```
                                        actual_churn  actual_rate  pred_churn  pred_rate  accuracy  precision  recall     f1  roc_auc  avg_precision   TP    TN   FP   FN
model                        threshold                                                                                                                                   
original-style (unscaled LR) 0.50                408        0.204         135      0.068     0.812      0.622   0.206  0.309    0.766          0.485   84  1541   51  324
                             0.25                408        0.204         607      0.304     0.742      0.412   0.613  0.493    0.766          0.485  250  1235  357  158
current pipeline (scaled LR) 0.50                408        0.204         132      0.066     0.812      0.621   0.201  0.304    0.779          0.490   82  1542   50  326
                             0.25                408        0.204         582      0.291     0.756      0.431   0.615  0.507    0.779          0.490  251  1261  331  157
```


## 2.a K=4: cluster profile (TRAIN rows, where K-Means was fitted)

```
   n_train  train_churn     age     balance  tenure  active  products  germany
c                                                                             
0     2766        0.207  35.696  120848.677   4.919   0.488     1.000    0.313
1     2620        0.105  35.733    1079.991   5.097   0.495     1.826    0.002
2     1588        0.202  36.839  121418.491   5.060   0.511     2.128    0.542
3     1026        0.451  59.026   79578.769   4.945   0.658     1.280    0.272
```


## 2.b K=2: cluster profile (TRAIN rows, where K-Means was fitted)

```
   n_train  train_churn     age     balance  tenure  active  products  germany
c                                                                             
0     3258        0.170  38.618    9726.020   5.072   0.518     1.861    0.038
1     4742        0.227  39.140  122283.852   4.965   0.516     1.303    0.398
```


## 3. K=4, current pipeline (scaled LR), threshold 0.5, TEST customers

```
           n  avg_age  avg_balance  avg_tenure  avg_active_rate  actual_churn  actual_rate  pred_churn  pred_rate  accuracy  precision  recall     f1  roc_auc roc_auc_ci95  avg_precision    ap_ci95  TP   TN  FP   FN
cluster                                                                                                                                                                                                                
0        714   36.297   121251.391       5.169            0.486           156        0.218          37      0.052     0.803      0.703   0.167  0.269    0.792    0.75-0.83          0.531  0.46-0.62  26  547  11  130
1        650   35.691      104.921       5.160            0.500            75        0.115           0      0.000     0.885        NaN   0.000    NaN    0.754    0.69-0.81          0.387  0.29-0.49   0  575   0   75
2        398   37.116   122633.810       4.759            0.465            77        0.193          21      0.053     0.814      0.571   0.156  0.245    0.683    0.62-0.75          0.358  0.27-0.48  12  312   9   65
3        238   58.454    75006.502       4.702            0.676           100        0.420          74      0.311     0.639      0.595   0.440  0.506    0.696    0.63-0.76          0.630  0.54-0.72  44  108  30   56
```


## 3. K=4, current pipeline (scaled LR), threshold 0.25, TEST customers

```
           n  avg_age  avg_balance  avg_tenure  avg_active_rate  actual_churn  actual_rate  pred_churn  pred_rate  accuracy  precision  recall     f1  roc_auc roc_auc_ci95  avg_precision    ap_ci95   TP   TN   FP  FN
cluster                                                                                                                                                                                                                 
0        714   36.297   121251.391       5.169            0.486           156        0.218         212      0.297     0.765      0.472   0.641  0.543    0.792    0.75-0.83          0.531  0.46-0.62  100  446  112  56
1        650   35.691      104.921       5.160            0.500            75        0.115          35      0.054     0.886      0.514   0.240  0.327    0.754    0.69-0.81          0.387  0.29-0.49   18  558   17  57
2        398   37.116   122633.810       4.759            0.465            77        0.193         148      0.372     0.651      0.291   0.558  0.382    0.683    0.62-0.75          0.358  0.27-0.48   43  216  105  34
3        238   58.454    75006.502       4.702            0.676           100        0.420         187      0.786     0.550      0.481   0.900  0.627    0.696    0.63-0.76          0.630  0.54-0.72   90   41   97  10
```


## 3. K=2, current pipeline (scaled LR), threshold 0.5, TEST customers

```
            n  avg_age  avg_balance  avg_tenure  avg_active_rate  actual_churn  actual_rate  pred_churn  pred_rate  accuracy  precision  recall     f1  roc_auc roc_auc_ci95  avg_precision    ap_ci95  TP   TN  FP   FN
cluster                                                                                                                                                                                                                 
0         808   38.811     8613.500       5.087            0.509           150        0.186          22      0.027     0.824      0.682    0.10  0.174    0.802    0.76-0.84          0.520  0.44-0.61  15  651   7  135
1        1192   38.960   122769.956       4.990            0.509           258        0.216         110      0.092     0.804      0.609    0.26  0.364    0.772    0.74-0.80          0.501  0.44-0.56  67  891  43  191
```


## 3. K=2, current pipeline (scaled LR), threshold 0.25, TEST customers

```
            n  avg_age  avg_balance  avg_tenure  avg_active_rate  actual_churn  actual_rate  pred_churn  pred_rate  accuracy  precision  recall     f1  roc_auc roc_auc_ci95  avg_precision    ap_ci95   TP   TN   FP  FN
cluster                                                                                                                                                                                                                  
0         808   38.811     8613.500       5.087            0.509           150        0.186         129       0.16     0.835      0.566   0.487  0.523    0.802    0.76-0.84          0.520  0.44-0.61   73  602   56  77
1        1192   38.960   122769.956       4.990            0.509           258        0.216         453       0.38     0.702      0.393   0.690  0.501    0.772    0.74-0.80          0.501  0.44-0.56  178  659  275  80
```


## 4. K=4, original-style vs current model, threshold 0.5

```
           n  orig_recall  curr_recall  orig_precision  curr_precision  orig_f1  curr_f1  orig_roc_auc  curr_roc_auc  orig_AP  curr_AP
cluster                                                                                                                               
0        714        0.173        0.167           0.643           0.703    0.273    0.269         0.781         0.792    0.517    0.531
1        650        0.000        0.000             NaN             NaN      NaN      NaN         0.732         0.754    0.358    0.387
2        398        0.156        0.156           0.462           0.571    0.233    0.245         0.644         0.683    0.325    0.358
3        238        0.450        0.440           0.672           0.595    0.539    0.506         0.715         0.696    0.660    0.630
```


## 4. K=4, original-style vs current model, threshold 0.25

```
           n  orig_recall  curr_recall  orig_precision  curr_precision  orig_f1  curr_f1  orig_roc_auc  curr_roc_auc  orig_AP  curr_AP
cluster                                                                                                                               
0        714        0.635        0.641           0.434           0.472    0.516    0.543         0.781         0.792    0.517    0.531
1        650        0.333        0.240           0.397           0.514    0.362    0.327         0.732         0.754    0.358    0.387
2        398        0.519        0.558           0.263           0.291    0.349    0.382         0.644         0.683    0.325    0.358
3        238        0.860        0.900           0.524           0.481    0.652    0.627         0.715         0.696    0.660    0.630
```


## 4. K=2, original-style vs current model, threshold 0.5

```
            n  orig_recall  curr_recall  orig_precision  curr_precision  orig_f1  curr_f1  orig_roc_auc  curr_roc_auc  orig_AP  curr_AP
cluster                                                                                                                                
0         808        0.113         0.10           0.739           0.682    0.197    0.174         0.783         0.802    0.512    0.520
1        1192        0.260         0.26           0.598           0.609    0.362    0.364         0.758         0.772    0.496    0.501
```


## 4. K=2, original-style vs current model, threshold 0.25

```
            n  orig_recall  curr_recall  orig_precision  curr_precision  orig_f1  curr_f1  orig_roc_auc  curr_roc_auc  orig_AP  curr_AP
cluster                                                                                                                                
0         808        0.513        0.487           0.527           0.566    0.520    0.523         0.783         0.802    0.512    0.520
1        1192        0.671        0.690           0.375           0.393    0.481    0.501         0.758         0.772    0.496    0.501
```


## 5. Active (1) vs inactive (0) members inside each cluster (TEST; current model)

```
                    n  actual_churn  actual_rate  pred_rate@0.5  recall@0.5  precision@0.5  pred_rate@0.25  recall@0.25  precision@0.25
K cluster active                                                                                                                       
4 0       1       347            46        0.133          0.000       0.000            NaN           0.066        0.239           0.478
          0       367           110        0.300          0.101       0.236          0.703           0.515        0.809           0.471
  1       1       325            23        0.071          0.000       0.000            NaN           0.003        0.043           1.000
          0       325            52        0.160          0.000       0.000            NaN           0.105        0.327           0.500
  2       1       185            28        0.151          0.005       0.036          1.000           0.141        0.286           0.308
          0       213            49        0.230          0.094       0.224          0.550           0.573        0.714           0.287
  3       1       161            34        0.211          0.193       0.118          0.129           0.683        0.706           0.218
          0        77            66        0.857          0.558       0.606          0.930           1.000        1.000           0.857
2 0       1       411            47        0.114          0.012       0.021          0.200           0.097        0.213           0.250
          0       397           103        0.259          0.043       0.136          0.824           0.224        0.612           0.708
  1       1       607            84        0.138          0.044       0.048          0.148           0.198        0.405           0.283
          0       585           174        0.297          0.142       0.362          0.759           0.569        0.828           0.432
```


## 5b. Same, TRAIN rows, K=4 (more customers per cell)

```
                     n  churn_rate
c IsActiveMember                  
0 0               1417       0.263
  1               1349       0.148
1 0               1322       0.129
  1               1298       0.081
2 0                777       0.246
  1                811       0.159
3 0                351       0.832
  1                675       0.253
```


## 6. Does adding cluster membership help? 5-fold stratified CV on the 8000 TRAIN rows (K-Means refit inside every fold)

```
                               roc_auc  roc_auc_sd      ap   ap_sd
variant                                                           
+ cluster membership, K=2       0.7736      0.0079  0.4859  0.0182
+ cluster membership, K=4       0.7625      0.0074  0.4692  0.0186
baseline (no cluster feature)   0.7633      0.0077  0.4642  0.0225
```


```
                           mean_dAP                                 dAP_per_fold  mean_dROC_AUC folds_improved_AP  paired_t_p_AP
variant                                                                                                                         
+ cluster membership, K=2    0.0217  +0.0152, +0.0346, +0.0276, +0.0087, +0.0223         0.0104               5/5         0.0088
+ cluster membership, K=4    0.0051  +0.0058, +0.0119, +0.0040, +0.0023, +0.0013        -0.0008               5/5         0.0544
```


Descriptive test-split check of the same variants (not used to decide anything):

```
                               test_roc_auc  test_ap
variant                                             
baseline (no cluster feature)        0.7788   0.4896
+ cluster membership, K=2            0.7948   0.5220
+ cluster membership, K=4            0.7758   0.4959
```

