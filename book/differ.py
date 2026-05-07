"""Diff utility for comparing Book versions."""

import difflib
from typing import List, Tuple, Optional


class BookDiffer:
    """Computes and formats diffs between Book versions."""
    
    def diff(self, old_content: str, new_content: str, context_lines: int = 3) -> str:
        """
        Generate a unified diff between two book versions.
        
        Args:
            old_content: Content of the older version
            new_content: Content of the newer version
            context_lines: Number of context lines around changes
            
        Returns:
            Unified diff string
        """
        old_lines = old_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)
        
        diff = difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile='previous version',
            tofile='current version',
            n=context_lines,
        )
        
        return ''.join(diff)
    
    def summarize_changes(self, old_content: str, new_content: str) -> dict:
        """
        Summarize what changed between versions.
        
        Args:
            old_content: Content of the older version
            new_content: Content of the newer version
            
        Returns:
            Dictionary with change summary
        """
        old_lines = set(old_content.splitlines())
        new_lines = set(new_content.splitlines())
        
        added = new_lines - old_lines
        removed = old_lines - new_lines
        
        # Filter out metadata lines (timestamps, etc.)
        meaningful_added = [
            line for line in added 
            if line.strip() and not line.startswith('Generated:') and not line.startswith('Total Learnings')
        ]
        meaningful_removed = [
            line for line in removed 
            if line.strip() and not line.startswith('Generated:') and not line.startswith('Total Learnings')
        ]
        
        return {
            'lines_added': len(meaningful_added),
            'lines_removed': len(meaningful_removed),
            'added_preview': list(meaningful_added)[:5],
            'removed_preview': list(meaningful_removed)[:5],
        }


def diff_books(old_content: str, new_content: str) -> str:
    """Convenience function to diff two book versions."""
    differ = BookDiffer()
    return differ.diff(old_content, new_content)
