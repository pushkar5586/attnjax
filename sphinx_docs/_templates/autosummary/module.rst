{{ name | escape | underline }}

Import path: ``{{ fullname }}``

.. automodule:: {{ fullname }}
   :no-members:

   {% block modules %}
   {% if modules %}
   .. rubric:: Submodules

   .. autosummary::
      :toctree:
      :recursive:

   {% for item in modules %}
      {{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block classes %}
   {% if classes %}
   .. rubric:: Classes

   {% for item in sort_by_source(fullname, classes) %}
   .. autoclass:: {{ item }}
      :members:
      :show-inheritance:
   {% endfor %}
   {% endif %}
   {% endblock %}

   {% block functions %}
   {% if functions %}
   .. rubric:: Functions

   {% for item in sort_by_source(fullname, functions) %}
   .. autofunction:: {{ item }}
   {% endfor %}
   {% endif %}
   {% endblock %}
