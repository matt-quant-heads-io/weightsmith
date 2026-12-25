"""Trusted controller only. Workers never receive the OpenRouter key."""

import json
import os
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def chat(body, *, timeout=540):
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                 data=json.dumps(body, allow_nan=False).encode(), headers={
                                     "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                                     "Content-Type": "application/json"})
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=timeout) as resp:
        return json.load(resp)
