# E8: statistical robustness of the crisis cells (original artefacts)

## SPY covid_2020: n=30, tail windows in CVaR95=2, non-overlapping 30d spans=1
- LSTM tail-window starts: 2020-02-06, 2020-02-07
- seed-only dCVaR% LSTM vs BS: +18.1, +53.6, +19.2, +19.9, +60.4
- block-length sensitivity (L: CI, P_improve): L=1->1 [+2,+76] P=0.01; L=2->2 [+0,+80] P=0.02; L=3->3 [-2,+80] P=0.04; L=5->5 [-4,+85] P=0.04; L=8->8 [-7,+92] P=0.04; L=10->10 [-10,+99] P=0.04; L=15->15 [-5,+97] P=0.04; L=20->20 [+3,+90] P=0.01; L=30->30 [+18,+60] P=0.00
- episode sign test (LSTM worst-window loss > BS): 1/1 episodes, p=1.0
- RSE vs LSTM: L=3 [-41.9,-16.5] P=1.00; L=30 [-41.4,-25.1] P=1.00

## SPY post_covid_2021: n=220, tail windows in CVaR95=11, non-overlapping 30d spans=8
- LSTM tail-window starts: 2021-09-20, 2021-09-21, 2021-09-22, 2021-09-23, 2021-09-24, 2021-09-27, 2021-09-28, 2021-10-07 ...
- seed-only dCVaR% LSTM vs BS: -7.7, -13.6, -5.5, -5.9, -5.4
- block-length sensitivity (L: CI, P_improve): L=1->1 [-15,-0] P=0.98; L=2->2 [-16,+1] P=0.95; L=3->3 [-16,+3] P=0.93; L=5->5 [-16,+7] P=0.89; L=8->8 [-16,+11] P=0.86; L=10->10 [-16,+13] P=0.84; L=15->15 [-16,+15] P=0.82; L=20->20 [-16,+19] P=0.80; L=30->30 [-17,+22] P=0.78
- episode sign test (LSTM worst-window loss > BS): 3/8 episodes, p=0.7265625
- RSE vs LSTM: L=3 [-6.4,+10.4] P=0.39; L=30 [-6.2,+10.9] P=0.38

## SPY gfc_2008: n=472, tail windows in CVaR95=24, non-overlapping 30d spans=16
- LSTM tail-window starts: 2008-08-27, 2008-08-28, 2008-09-03, 2008-09-04, 2008-09-05, 2008-09-09, 2008-09-10, 2008-09-11 ...
- seed-only dCVaR% LSTM vs BS: +51.3, +68.8, +53.1, +50.5, +66.4
- block-length sensitivity (L: CI, P_improve): L=1->1 [+40,+80] P=0.00; L=2->2 [+36,+83] P=0.00; L=3->3 [+30,+85] P=0.00; L=5->5 [+21,+86] P=0.00; L=8->8 [+8,+88] P=0.01; L=10->10 [+0,+88] P=0.02; L=15->15 [-14,+89] P=0.06; L=20->20 [-20,+88] P=0.09; L=30->30 [-22,+86] P=0.13
- episode sign test (LSTM worst-window loss > BS): 3/16 episodes, p=0.021270751953125
- RSE vs LSTM: L=3 [-24.8,-1.6] P=0.98; L=30 [-27.4,+19.7] P=0.86

## NIFTY covid_2020: n=26, tail windows in CVaR95=2, non-overlapping 30d spans=1
- LSTM tail-window starts: 2020-02-03, 2020-02-18
- seed-only dCVaR% LSTM vs BS: +4.2, +18.7, +0.4, +1.5, +45.5
- block-length sensitivity (L: CI, P_improve): L=1->1 [-13,+63] P=0.25; L=2->2 [-12,+67] P=0.23; L=3->3 [-11,+74] P=0.22; L=5->5 [-11,+87] P=0.22; L=8->8 [-9,+111] P=0.21; L=10->10 [-8,+131] P=0.20; L=15->15 [-7,+102] P=0.17; L=20->20 [-8,+66] P=0.18; L=30->26 [+0,+46] P=0.00
- episode sign test (LSTM worst-window loss > BS): 1/1 episodes, p=1.0
- RSE vs LSTM: L=3 [-32.0,+22.7] P=0.50; L=30 [-25.0,+13.0] P=0.60

## NIFTY gfc_2008: n=402, tail windows in CVaR95=21, non-overlapping 30d spans=14
- LSTM tail-window starts: 2007-12-06, 2007-12-07, 2007-12-10, 2007-12-11, 2007-12-14, 2007-12-17, 2007-12-18, 2007-12-27 ...
- seed-only dCVaR% LSTM vs BS: +44.8, +72.9, +49.5, +54.5, +88.0
- block-length sensitivity (L: CI, P_improve): L=1->1 [+34,+99] P=0.00; L=2->2 [+30,+101] P=0.00; L=3->3 [+28,+103] P=0.00; L=5->5 [+23,+104] P=0.00; L=8->8 [+17,+106] P=0.00; L=10->10 [+15,+106] P=0.00; L=15->15 [+10,+106] P=0.00; L=20->20 [+8,+107] P=0.01; L=30->30 [+4,+109] P=0.02
- episode sign test (LSTM worst-window loss > BS): 6/14 episodes, p=0.79052734375
- RSE vs LSTM: L=3 [-10.6,+24.6] P=0.34; L=30 [-10.5,+39.4] P=0.28
