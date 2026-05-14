# Import necessary libraries
import matplotlib.pyplot as plt
import random

# ---------------------------------------------
# Part 1: Simple Line Plot
# ---------------------------------------------

# Generate Data
x = list(range(1, 11))
y = [i**2 for i in x]

# Create a Line Plot
plt.plot(x, y)

# Add Labels and Title
plt.title("Squares of Numbers")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")

# Display the Plot
plt.show()


# ---------------------------------------------
# Part 2: Scatter Plot
# ---------------------------------------------

# Generate Random Data
x_scatter = [random.randint(0, 100) for _ in range(50)]
y_scatter = [random.randint(0, 100) for _ in range(50)]

# Create a Scatter Plot
plt.scatter(x_scatter, y_scatter)

# Add Labels and Title
plt.title("Random Scatter Plot")
plt.xlabel("X Values")
plt.ylabel("Y Values")

# Display the Plot
plt.show()


# ---------------------------------------------
# Part 3: Bar Chart
# ---------------------------------------------

# Generate Categorical Data
categories = ["A", "B", "C", "D"]
values = [20, 35, 30, 25]

# Create a Bar Chart
plt.bar(categories, values)

# Add Labels and Title
plt.title("Category Values")
plt.xlabel("Categories")
plt.ylabel("Values")

# Display the Plot
plt.show()


# ---------------------------------------------
# Part 4: Customization
# ---------------------------------------------

# Customized Line Plot
plt.plot(x, y, color='red', linestyle='--')  # red dashed line
plt.title("Squares of Numbers (Customized)")
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.grid(True)  # add grid
plt.show()

# Customized Scatter Plot
plt.scatter(x_scatter, y_scatter, color='purple', s=80, label='Data Points')  # bigger purple markers
plt.title("Random Scatter Plot (Customized)")
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.legend()  # add legend
plt.show()
