candidates = [
    'recbole.utils',
    'recbole.utils.utils',
    'recbole.utils.utils_func',
    'recbole.utils.loader',
]
for c in candidates:
    try:
        m=__import__(c, fromlist=['*'])
        print(c, '-> has get_model?', hasattr(m,'get_model'))
    except Exception as e:
        print('failed import', c, e)
