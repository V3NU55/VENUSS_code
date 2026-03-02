#!/usr/bin/env python3
"""
Adaptive Rate Limiter for LLM Evaluation

Dynamically adjusts rate limits based on:
- Model type and known rate limits
- Recent response times
- Error patterns
- Time of day considerations
"""

import time
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass
class RateLimitConfig:
    """Rate limiting configuration for a model"""
    base_delay: float           # Minimum delay between requests
    max_delay: float           # Maximum delay between requests
    backoff_factor: float      # Multiplier when rate limited
    success_reduction: float   # Reduction factor on success
    batch_size: int           # Requests per batch
    batch_delay: float        # Delay between batches

class AdaptiveRateLimiter:
    """Smart rate limiter that adapts to API behavior"""
    
    # Model-specific base configurations
    MODEL_CONFIGS = {
        "gemini-2.5-pro": RateLimitConfig(
            base_delay=2.0,      # 2 seconds between requests
            max_delay=60.0,      # Max 1 minute delay
            backoff_factor=2.0,  # Double on rate limit
            success_reduction=0.9, # Reduce by 10% on success
            batch_size=5,        # 5 requests per batch
            batch_delay=10.0     # 10 seconds between batches
        ),
        "gemini-2.5-flash": RateLimitConfig(
            base_delay=1.5,      # Faster model, slightly less delay
            max_delay=45.0,
            backoff_factor=1.8,
            success_reduction=0.9,
            batch_size=8,        # Larger batches for faster model
            batch_delay=8.0
        ),
        "gemini-2.0-flash-exp": RateLimitConfig(
            base_delay=1.0,
            max_delay=30.0,
            backoff_factor=1.5,
            success_reduction=0.95,
            batch_size=10,
            batch_delay=5.0
        ),
        # Default for other models
        "default": RateLimitConfig(
            base_delay=0.5,
            max_delay=20.0,
            backoff_factor=1.5,
            success_reduction=0.95,
            batch_size=15,
            batch_delay=3.0
        )
    }
    
    def __init__(self, save_file: str = "rate_limit_state.json"):
        """Initialize adaptive rate limiter"""
        self.save_file = Path(save_file)
        self.model_states = {}  # Current delay for each model
        self.request_history = {}  # Recent request timing history
        self.batch_counters = {}  # Track batch progress
        
        # Load previous state if available
        self.load_state()
    
    def get_config(self, model_name: str) -> RateLimitConfig:
        """Get rate limit config for model"""
        return self.MODEL_CONFIGS.get(model_name, self.MODEL_CONFIGS["default"])
    
    def get_current_delay(self, model_name: str) -> float:
        """Get current delay for model"""
        if model_name not in self.model_states:
            config = self.get_config(model_name)
            self.model_states[model_name] = {
                "current_delay": config.base_delay,
                "last_request": None,
                "consecutive_successes": 0,
                "consecutive_failures": 0
            }
        
        return self.model_states[model_name]["current_delay"]
    
    def wait_for_request(self, model_name: str) -> float:
        """Wait appropriate time before next request"""
        config = self.get_config(model_name)
        state = self.model_states.get(model_name, {})
        
        # Check if we need batch delay
        batch_count = self.batch_counters.get(model_name, 0)
        if batch_count >= config.batch_size:
            print(f"⏳ Batch limit reached for {model_name}, waiting {config.batch_delay}s...")
            time.sleep(config.batch_delay)
            self.batch_counters[model_name] = 0
        
        # Wait for current delay
        current_delay = self.get_current_delay(model_name)
        
        # Check time since last request
        last_request = state.get("last_request")
        if last_request:
            elapsed = time.time() - last_request
            remaining_delay = max(0, current_delay - elapsed)
            if remaining_delay > 0:
                print(f"⏱️  Rate limiting {model_name}: waiting {remaining_delay:.1f}s")
                time.sleep(remaining_delay)
        
        # Update state
        self.model_states[model_name]["last_request"] = time.time()
        self.batch_counters[model_name] = self.batch_counters.get(model_name, 0) + 1
        
        return current_delay
    
    def record_success(self, model_name: str, response_time: float):
        """Record successful request"""
        config = self.get_config(model_name)
        state = self.model_states[model_name]
        
        # Reduce delay on success
        state["current_delay"] = max(
            config.base_delay,
            state["current_delay"] * config.success_reduction
        )
        
        state["consecutive_successes"] += 1
        state["consecutive_failures"] = 0
        
        # Track response times
        if model_name not in self.request_history:
            self.request_history[model_name] = []
        
        self.request_history[model_name].append({
            "timestamp": time.time(),
            "response_time": response_time,
            "success": True
        })
        
        # Keep only last 50 requests
        self.request_history[model_name] = self.request_history[model_name][-50:]
        
        self.save_state()
    
    def record_rate_limit(self, model_name: str):
        """Record rate limit hit"""
        config = self.get_config(model_name)
        state = self.model_states[model_name]
        
        # Increase delay on rate limit
        state["current_delay"] = min(
            config.max_delay,
            state["current_delay"] * config.backoff_factor
        )
        
        state["consecutive_failures"] += 1
        state["consecutive_successes"] = 0
        
        # Track failure
        if model_name not in self.request_history:
            self.request_history[model_name] = []
            
        self.request_history[model_name].append({
            "timestamp": time.time(),
            "response_time": None,
            "success": False,
            "error_type": "rate_limit"
        })
        
        print(f"⚠️  Rate limit hit for {model_name}, delay increased to {state['current_delay']:.1f}s")
        self.save_state()
    
    def get_statistics(self, model_name: str) -> Dict:
        """Get rate limiting statistics for model"""
        if model_name not in self.request_history:
            return {"message": "No history available"}
        
        history = self.request_history[model_name]
        recent_history = [h for h in history if time.time() - h["timestamp"] < 3600]  # Last hour
        
        successes = [h for h in recent_history if h["success"]]
        failures = [h for h in recent_history if not h["success"]]
        
        avg_response_time = None
        if successes:
            response_times = [h["response_time"] for h in successes if h["response_time"]]
            if response_times:
                avg_response_time = sum(response_times) / len(response_times)
        
        return {
            "current_delay": self.get_current_delay(model_name),
            "requests_last_hour": len(recent_history),
            "success_rate": len(successes) / len(recent_history) if recent_history else 0,
            "avg_response_time": avg_response_time,
            "consecutive_successes": self.model_states.get(model_name, {}).get("consecutive_successes", 0),
            "consecutive_failures": self.model_states.get(model_name, {}).get("consecutive_failures", 0)
        }
    
    def save_state(self):
        """Save current state to file"""
        try:
            state = {
                "model_states": self.model_states,
                "batch_counters": self.batch_counters,
                "timestamp": time.time()
            }
            
            with open(self.save_file, 'w') as f:
                json.dump(state, f, indent=2)
                
        except Exception as e:
            print(f"Warning: Could not save rate limit state: {e}")
    
    def load_state(self):
        """Load previous state from file"""
        try:
            if self.save_file.exists():
                with open(self.save_file, 'r') as f:
                    state = json.load(f)
                
                # Only load recent state (last 4 hours)
                if time.time() - state.get("timestamp", 0) < 14400:
                    self.model_states = state.get("model_states", {})
                    self.batch_counters = state.get("batch_counters", {})
                    print("📁 Loaded previous rate limiting state")
                else:
                    print("🔄 Previous state too old, starting fresh")
                    
        except Exception as e:
            print(f"Warning: Could not load rate limit state: {e}")
    
    def print_summary(self):
        """Print rate limiting summary for all models"""
        print("\nRate Limiting Summary")
        print("=" * 60)
        
        for model_name in self.model_states:
            stats = self.get_statistics(model_name)
            print(f"\n{model_name}:")
            print(f"   Current delay: {stats['current_delay']:.1f}s")
            print(f"   Requests/hour: {stats['requests_last_hour']}")
            print(f"   Success rate: {stats['success_rate']:.1%}")
            if stats['avg_response_time']:
                print(f"   Avg response: {stats['avg_response_time']:.1f}s")
            print(f"   Consecutive: {stats['consecutive_successes']} successes / {stats['consecutive_failures']} failures")

# Singleton instance
rate_limiter = AdaptiveRateLimiter()