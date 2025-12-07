#!/usr/bin/env python3
"""
Grafana Loki Log Extractor and Structurer

Extracts logs from Grafana Loki and structures them in LogHub format:
- log_templates.csv: Event patterns with placeholders
- log_structured.csv: Structured logs with event IDs

Author: Biraj Mukherjee
Date: November 2025
"""

import requests
import pandas as pd
import re
from datetime import datetime, timedelta
from collections import defaultdict
import json
import os
from typing import List, Dict, Tuple
import hashlib

class LokiLogExtractor:
    """Extract logs from Grafana Loki and structure them."""
    
    def __init__(self, grafana_url: str, api_token: str = None):
        """
        Initialize Loki extractor.
        
        Args:
            grafana_url: Base URL of Grafana instance (e.g., https://grafana.maersk.io)
            api_token: API token for authentication (optional if using session cookies)
        """
        self.grafana_url = grafana_url.rstrip('/')
        self.loki_api_url = f"{self.grafana_url}/api/datasources/proxy/1/loki/api/v1"
        self.headers = {}
        if api_token:
            self.headers['Authorization'] = f'Bearer {api_token}'
    
    def extract_logs(self, 
                     query: str,
                     start_time: datetime,
                     end_time: datetime,
                     limit: int = 5000) -> List[Dict]:
        """
        Extract logs from Loki.
        
        Args:
            query: LogQL query string
            start_time: Start datetime
            end_time: End datetime
            limit: Maximum number of logs to fetch
            
        Returns:
            List of log entries
        """
        print(f"Extracting logs from {start_time} to {end_time}...")
        
        # Loki query_range endpoint
        url = f"{self.loki_api_url}/query_range"
        
        params = {
            'query': query,
            'start': int(start_time.timestamp() * 1e9),  # nanoseconds
            'end': int(end_time.timestamp() * 1e9),
            'limit': limit,
            'direction': 'backward'
        }
        
        try:
            response = requests.get(url, params=params, headers=self.headers, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if data['status'] != 'success':
                print(f"Error: {data}")
                return []
            
            # Extract log entries
            logs = []
            for stream in data['data']['result']:
                labels = stream['stream']
                for entry in stream['values']:
                    timestamp_ns, log_line = entry
                    timestamp_dt = datetime.fromtimestamp(int(timestamp_ns) / 1e9)
                    
                    logs.append({
                        'timestamp': timestamp_dt,
                        'log_line': log_line,
                        'labels': labels
                    })
            
            print(f"✓ Extracted {len(logs)} log entries")
            return logs
        
        except requests.exceptions.RequestException as e:
            print(f"Error fetching logs: {e}")
            return []
    
    def parse_log_line(self, log_line: str) -> Dict:
        """
        Parse a log line to extract components.
        
        Args:
            log_line: Raw log line
            
        Returns:
            Dictionary with parsed components
        """
        # Common log patterns
        patterns = [
            # Standard format: 2023-11-02 10:30:45 INFO [component] Message
            r'^(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+(?P<level>\w+)\s+\[?(?P<component>[^\]]+)\]?\s+(?P<message>.+)$',
            
            # ISO format: 2023-11-02T10:30:45.123Z [INFO] [component] Message
            r'^(?P<date>\d{4}-\d{2}-\d{2})T(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)[Z]?\s+\[?(?P<level>\w+)\]?\s+\[?(?P<component>[^\]]+)\]?\s+(?P<message>.+)$',
            
            # Kubernetes format: level=info component=xxx msg="message"
            r'^level=(?P<level>\w+)\s+.*?component=(?P<component>\S+).*?msg="(?P<message>[^"]+)"',
            
            # Simple format with level: INFO: Message
            r'^(?P<level>\w+):\s+(?P<message>.+)$',
            
            # Just message (no structure)
            r'^(?P<message>.+)$'
        ]
        
        for pattern in patterns:
            match = re.match(pattern, log_line, re.IGNORECASE)
            if match:
                parsed = match.groupdict()
                
                # Fill in missing fields
                if 'date' not in parsed:
                    parsed['date'] = ''
                if 'time' not in parsed:
                    parsed['time'] = ''
                if 'level' not in parsed:
                    parsed['level'] = 'UNKNOWN'
                if 'component' not in parsed:
                    parsed['component'] = 'default'
                if 'message' not in parsed:
                    parsed['message'] = log_line
                
                return parsed
        
        # Fallback
        return {
            'date': '',
            'time': '',
            'level': 'UNKNOWN',
            'component': 'default',
            'message': log_line
        }
    
    def create_template(self, message: str) -> str:
        """
        Create a log template by replacing variable parts with <*>.
        
        Uses simple heuristics to identify variable parts:
        - Numbers
        - IPs
        - UUIDs
        - Paths
        - Timestamps
        - Hex values
        
        Args:
            message: Log message
            
        Returns:
            Template with <*> placeholders
        """
        template = message
        
        # Replace common variable patterns
        replacements = [
            (r'\b\d+\.\d+\.\d+\.\d+\b', '<*>'),  # IP addresses
            (r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b', '<*>'),  # UUIDs
            (r'\b[0-9a-f]{32,}\b', '<*>'),  # Long hex strings
            (r'\b0x[0-9a-f]+\b', '<*>'),  # Hex values
            (r'/[\w\-./]+', '<*>'),  # File paths
            (r'\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', '<*>'),  # ISO timestamps
            (r'\b\d{4}/\d{2}/\d{2}', '<*>'),  # Date
            (r'\b\d{2}:\d{2}:\d{2}', '<*>'),  # Time
            (r'\b\d+\.\d+\s*(ms|MB|GB|KB|s|bytes?)\b', '<*>'),  # Measurements
            (r'\b\d+\b', '<*>'),  # Plain numbers
            (r'\w+@\w+\.\w+', '<*>'),  # Email addresses
            (r'https?://[^\s]+', '<*>'),  # URLs
        ]
        
        for pattern, replacement in replacements:
            template = re.sub(pattern, replacement, template, flags=re.IGNORECASE)
        
        # Normalize multiple consecutive <*>
        template = re.sub(r'(<\*>\s*){2,}', '<*> ', template)
        
        return template.strip()
    
    def structure_logs(self, logs: List[Dict]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Structure logs into templates and structured format.
        
        Args:
            logs: List of log entries
            
        Returns:
            Tuple of (templates_df, structured_df)
        """
        print("Structuring logs...")
        
        # Parse all logs
        parsed_logs = []
        template_map = {}  # template -> event_id
        template_counts = defaultdict(int)
        event_counter = 1
        
        for idx, log_entry in enumerate(logs, 1):
            # Parse log line
            parsed = self.parse_log_line(log_entry['log_line'])
            
            # Create template
            template = self.create_template(parsed['message'])
            template_counts[template] += 1
            
            # Assign event ID
            if template not in template_map:
                template_map[template] = f"E{event_counter}"
                event_counter += 1
            
            event_id = template_map[template]
            
            # Use timestamp from log entry if date/time not in message
            if not parsed['date']:
                parsed['date'] = log_entry['timestamp'].strftime('%y/%m/%d')
            if not parsed['time']:
                parsed['time'] = log_entry['timestamp'].strftime('%H:%M:%S')
            
            # Store structured log
            parsed_logs.append({
                'LineId': idx,
                'Date': parsed['date'],
                'Time': parsed['time'],
                'Level': parsed['level'].upper(),
                'Component': parsed['component'],
                'Content': parsed['message'],
                'EventId': event_id,
                'EventTemplate': template
            })
        
        # Create templates dataframe
        templates_data = [
            {'EventId': template_map[template], 'EventTemplate': template}
            for template in sorted(template_map.keys(), key=lambda t: int(template_map[t][1:]))
        ]
        templates_df = pd.DataFrame(templates_data)
        
        # Create structured logs dataframe
        structured_df = pd.DataFrame(parsed_logs)
        
        print(f"✓ Created {len(templates_df)} unique templates from {len(structured_df)} logs")
        
        return templates_df, structured_df


def extract_from_grafana_url(grafana_url: str,
                             query: str,
                             days: int = 7,
                             output_prefix: str = "loki_logs",
                             api_token: str = None):
    """
    Extract logs from Grafana Loki and save to CSV files.
    
    Args:
        grafana_url: Grafana base URL
        query: LogQL query
        days: Number of days to look back
        output_prefix: Prefix for output files
        api_token: API token for authentication
    """
    # Initialize extractor
    extractor = LokiLogExtractor(grafana_url, api_token)
    
    # Calculate time range
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    
    # Extract logs
    logs = extractor.extract_logs(query, start_time, end_time, limit=5000)
    
    if not logs:
        print("No logs extracted. Check your query and authentication.")
        return
    
    # Structure logs
    templates_df, structured_df = extractor.structure_logs(logs)
    
    # Save to CSV
    templates_file = f"{output_prefix}_templates.csv"
    structured_file = f"{output_prefix}_structured.csv"
    
    templates_df.to_csv(templates_file, index=False)
    structured_df.to_csv(structured_file, index=False)
    
    print(f"\n✅ Files created:")
    print(f"  • {templates_file} ({len(templates_df)} templates)")
    print(f"  • {structured_file} ({len(structured_df)} log entries)")
    
    # Print sample
    print(f"\n📊 Sample templates:")
    print(templates_df.head(10).to_string(index=False))


def main():
    """Main function with example usage."""
    
    print("="*70)
    print(" "*15 + "GRAFANA LOKI LOG EXTRACTOR")
    print("="*70)
    
    # Configuration
    GRAFANA_URL = "https://grafana.maersk.io"
    
    # LogQL query from your URL
    QUERY = '{k8s_cluster="hybrid-cloud-prod-aks1-emea", namespace="apmt-cdh"}'
    
    # API Token (you need to create this in Grafana)
    # Go to: Configuration -> API Keys -> New API Key
    API_TOKEN = os.environ.get('GRAFANA_API_TOKEN', None)
    
    if not API_TOKEN:
        print("\n⚠️  WARNING: No API token provided!")
        print("   Set GRAFANA_API_TOKEN environment variable or pass token directly")
        print("   The script will try without authentication (may not work)\n")
    
    # Extract logs
    try:
        extract_from_grafana_url(
            grafana_url=GRAFANA_URL,
            query=QUERY,
            days=7,
            output_prefix="apmt_cdh_logs",
            api_token=API_TOKEN
        )
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Ensure you have access to the Grafana instance")
        print("2. Create an API token in Grafana (Configuration -> API Keys)")
        print("3. Set the token: export GRAFANA_API_TOKEN='your-token-here'")
        print("4. Check your VPN connection if required")


if __name__ == "__main__":
    main()

