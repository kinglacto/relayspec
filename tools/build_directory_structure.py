"""Compatibility entry point for the safe, read-only workspace indexer.

Historical versions mutated inventories and removed source snapshots. Index
generation now writes directory_structure.md only.
"""
from index_research_workspace import main

if __name__ == '__main__':
    main()
