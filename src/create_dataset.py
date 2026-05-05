import pandas as pd


data = [
    # weight_loss - 17 examples
    ["I want to lose weight.", "weight_loss"],
    ["I want to burn fat.", "weight_loss"],
    ["I want to lose belly fat.", "weight_loss"],
    ["I want to slim down.", "weight_loss"],
    ["I want to drop a few kilos.", "weight_loss"],
    ["My goal is to reduce body fat.", "weight_loss"],
    ["I want to get leaner.", "weight_loss"],
    ["I want to lose weight in a healthy way.", "weight_loss"],
    ["I need workouts that help me burn calories.", "weight_loss"],
    ["I want to reduce my waist size.", "weight_loss"],
    ["I want to feel lighter and fitter.", "weight_loss"],
    ["I am trying to cut fat.", "weight_loss"],
    ["I want to lose extra fat before summer.", "weight_loss"],
    ["My main goal is fat loss.", "weight_loss"],
    ["I want to tone up and lose fat.", "weight_loss"],
    ["I want to stop gaining weight.", "weight_loss"],
    ["I want to manage my weight better.", "weight_loss"],

    # muscle_gain - 17 examples
    ["I want to build muscle.", "muscle_gain"],
    ["I want bigger glutes and legs.", "muscle_gain"],
    ["I want to gain muscle mass.", "muscle_gain"],
    ["I want bigger arms.", "muscle_gain"],
    ["I want to grow my chest and back.", "muscle_gain"],
    ["My goal is muscle growth.", "muscle_gain"],
    ["I want to gain lean muscle.", "muscle_gain"],
    ["I want to look more muscular.", "muscle_gain"],
    ["I need a workout plan for hypertrophy.", "muscle_gain"],
    ["I want to increase the size of my legs.", "muscle_gain"],
    ["I want to build my shoulders.", "muscle_gain"],
    ["I want to add muscle to my body.", "muscle_gain"],
    ["I want to bulk up.", "muscle_gain"],
    ["I want bigger quads and hamstrings.", "muscle_gain"],
    ["I want to build a more muscular physique.", "muscle_gain"],
    ["I want my upper body to look bigger.", "muscle_gain"],
    ["I want to gain size, not just strength.", "muscle_gain"],

    # strength - 17 examples
    ["I want to get stronger.", "strength"],
    ["I want to lift heavier weights.", "strength"],
    ["I want to improve my squat.", "strength"],
    ["I want to improve my deadlift.", "strength"],
    ["I want to become stronger in the gym.", "strength"],
    ["My goal is to increase my strength.", "strength"],
    ["I want to improve my bench press.", "strength"],
    ["I want to lift more weight safely.", "strength"],
    ["I want to get stronger at compound exercises.", "strength"],
    ["I want to increase my one rep max.", "strength"],
    ["I want to train for power.", "strength"],
    ["I want to become stronger, not necessarily bigger.", "strength"],
    ["I want to improve my lifting performance.", "strength"],
    ["I want to build functional strength.", "strength"],
    ["I want to feel physically stronger.", "strength"],
    ["I want to progress in heavy lifting.", "strength"],
    ["I want a strength-focused workout plan.", "strength"],

    # endurance - 17 examples
    ["I want to run longer.", "endurance"],
    ["I want better stamina.", "endurance"],
    ["I want to improve my cardio.", "endurance"],
    ["I want to get less tired when running.", "endurance"],
    ["I want to prepare for a 10k run.", "endurance"],
    ["My goal is to improve endurance.", "endurance"],
    ["I want to cycle longer distances.", "endurance"],
    ["I want to improve my conditioning.", "endurance"],
    ["I want to last longer during workouts.", "endurance"],
    ["I want to improve my aerobic fitness.", "endurance"],
    ["I want better cardiovascular health.", "endurance"],
    ["I want to run without stopping so often.", "endurance"],
    ["I want to train for a long race.", "endurance"],
    ["I want to improve my breathing during exercise.", "endurance"],
    ["I want more energy during cardio sessions.", "endurance"],
    ["I want to build stamina for football.", "endurance"],
    ["I want to swim longer without getting exhausted.", "endurance"],

    # flexibility - 16 examples
    ["I want to become more flexible.", "flexibility"],
    ["I want better mobility.", "flexibility"],
    ["I want to stretch more.", "flexibility"],
    ["My hips feel tight.", "flexibility"],
    ["I want better range of motion.", "flexibility"],
    ["I want to improve my flexibility.", "flexibility"],
    ["I want to feel less stiff.", "flexibility"],
    ["I need a stretching routine.", "flexibility"],
    ["I want to improve my hip mobility.", "flexibility"],
    ["My hamstrings are very tight.", "flexibility"],
    ["I want to move more freely.", "flexibility"],
    ["I want better shoulder mobility.", "flexibility"],
    ["I want to improve my posture with mobility work.", "flexibility"],
    ["I want to be able to touch my toes.", "flexibility"],
    ["I want to reduce stiffness after sitting.", "flexibility"],
    ["I want to improve my mobility for squats.", "flexibility"],

    # general_health - 16 examples
    ["I want to be healthier.", "general_health"],
    ["I want to start exercising.", "general_health"],
    ["I want to feel better and have more energy.", "general_health"],
    ["I want a balanced fitness routine.", "general_health"],
    ["I want to be more active.", "general_health"],
    ["My goal is general fitness.", "general_health"],
    ["I want to improve my overall health.", "general_health"],
    ["I want to build a healthier lifestyle.", "general_health"],
    ["I want to move more during the week.", "general_health"],
    ["I want to create a simple exercise habit.", "general_health"],
    ["I want to feel healthier in daily life.", "general_health"],
    ["I want to improve my wellness.", "general_health"],
    ["I want to exercise regularly.", "general_health"],
    ["I want a beginner-friendly fitness routine.", "general_health"],
    ["I want to take better care of my body.", "general_health"],
    ["I want to be fit and healthy overall.", "general_health"],
]


df = pd.DataFrame(data, columns=["text", "label"])

df.to_csv("data/fitness_goals_dataset.csv", index=False)

print("Dataset created!")
print("Number of examples:", len(df))
print()
print("Examples per class:")
print(df["label"].value_counts())