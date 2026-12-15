.. _installation:

Installation
============

The package is exclusively written in python and requires python 3.10 or higher.
Currently, only the installation via pip is supported.

To install the package via pip, simply type

.. code-block:: bash

    pip install gammaALPs

The following packages are required and will be installed (if not already present):

 * numpy >= 1.22
 * scipy >= 1.8
 * astropy >= 5.0
 * numba >= 0.56
 * ebltable >= 0.6

The `ebltable package <https://github.com/me-manu/ebltable/>`_ is a small package for the interpolation and
calculation of the absorption of gamma rays on the extragalactic background light (EBL).
It can be installed using pip or from conda-forge:

.. code-block:: bash

    pip install ebltable
    # or
    conda install -c conda-forge ebltable
