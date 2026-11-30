"""Native method boundary: launch construction and helpers that determine native behaviour.

Modules here must stay free of controller, LLM and reporting imports so that a
method qualification receipt can bind their import closure (trex.closure.v1).
"""
