1. Setup your workspace:

    ```python3
    from __future__ import print_function
    from __future__ import absolute_import
    from __future__ import division

    import pandas as pd
    import numpy as np

    from py_metrics import caches, nlcom
    from py_metrics.regress import Reg

    frame = pd.read_csv(caches.data_path('cps09mar.txt'))

    frame['intercept'] = 1.0
    frame['experience'] = np.maximum(frame['age'] - frame['education'] - 6, 0)
    frame['experience^2'] = frame['experience'] ** 2
    frame['experience^2/100'] = frame['experience'] ** 2 / 100

    frame['wage'] = frame['earnings'] / (frame['week'] * frame['hours'])
    frame['log(wage)'] = np.log(frame['wage'])
    ```


2. Fit a regression:

    ``` python3
    y = 'log(wage)'
    x = ['education', 'experience', 'experience^2/100', 'intercept']

    reg = Reg(x, y)
    reg.fit(frame)
    reg.summarize()
    ```

3. Estimate a covariance matrix for a function of the estimated parameters:

    ```python3
    R = np.array([[100, 0, 0, 0], [0, 100, 20, 0]])
    theta = np.matmul(R, reg.beta)
    gradient = lambda beta: np.transpose(R)
    vce = pd.DataFrame(
        nlcom.vce(reg, gradient=gradient),
        index=['theta_1', 'theta_2'],
        columns=['theta_1', 'theta_2'])
    print(vce)
    ```

Additional examples with more detail are available in the examples directory.