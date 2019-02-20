
1. Setup your workspace:

    ```python3
    from __future__ import print_function
    from __future__ import absolute_import
    from __future__ import division

    import pandas as pd
    import numpy as np

    from py_metrics import caches
    from py_metrics.regress import Reg

    frame = pd.read_csv(caches.data_path('cps09mar.txt'))
    frame['intercept'] = 1.0
    frame['wage'] = frame['earnings'] / (frame['week'] * frame['hours'])
    frame['log(wage)'] = np.log(frame['wage'])
    ```


2. Fit the regression:

    ``` python3
    # Initialize
    x = ['intercept', 'female', 'education']
    y = 'log(wage)'
    reg = Reg(x, y)

    # Fit regression
    reg.fit(frame)
    reg.summarize()
    ```

3. Estimate a covariance matrix:

    ```python3
    vce = pd.DataFrame(
        reg.vce('hc3'),
        index=reg.x_cols,
        columns=reg.x_cols)
    print(vce)
    ```

Additional examples with more detail are available in the examples directory.