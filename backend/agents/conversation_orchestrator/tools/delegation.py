import json

from agents.college_data.agent import CollegeDataAgent
from agents.college_research.agent import CollegeResearchAgent
from agents.college_recommendation.agent import CollegeRecommendationAgent
from agents.major_discovery.agent import MajorDiscoveryAgent

SPECIALISTS = {
    "data": CollegeDataAgent,
    "majors": MajorDiscoveryAgent,
    "research": CollegeResearchAgent,
    "recommend": CollegeRecommendationAgent,
}


def request_for(route, question, profile):
    if route == "recommend":
        return f"{question}\nUse this current profile, replacing any previous one: {json.dumps(profile)}"
    if route == "majors" and profile.get("interests"):
        return f"{question}\nCurrent interests: {profile['interests']}"
    if route == "data" and profile.get("residency"):
        return f"{question}\nCurrent state of residence: {profile['residency']}"
    return question
