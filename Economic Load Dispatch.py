import numpy as np
import pandas as pd


file_path = "E:\\folder_content_of_drive_E\\Downloads_DriveC_folders\\Question banks and notes\\M.tech_IITKGP\\1st_SEM\\Power_&_Energy_Lab\\Python_LAB\\Assignment_4\\Assignment_4.xlsx"

unit_data = pd.read_excel(file_path, sheet_name="H_matrix")
B_matrix = pd.read_excel(file_path, sheet_name="B_matrix0") * 1e-4

# Extract data
c = unit_data['a'].to_numpy()
b = unit_data['b'].to_numpy()
a = unit_data['c'].to_numpy()
fuel_cost = unit_data['FuelCost'].to_numpy()
Pmin = unit_data['Pmin'].to_numpy()
Pmax = unit_data['Pmax'].to_numpy()
B = B_matrix.to_numpy()

# Input Data
Pd = 190    # Load demand in MW
tol = 1e-5       # Convergence tolerance
max_iter = 100  # Safety limit

# Step 1: Convert to Cost Equation
A = a * fuel_cost
Bcoef = b * fuel_cost
Ccoef = c * fuel_cost
n = len(A)


# Step 2: Lambda-Iteration WITHOUT LOSSES
lam =  np.max(Bcoef)   # Initial guess   10
diff = 1.0
itr = 0

while abs(diff) > tol and itr < max_iter:
    itr += 1
    # Compute power output for each generator
    P = (lam - Bcoef) / (2 * Ccoef)     # Pi = (lambdai - bi)/(2ai)
    P = np.clip(P, Pmin, Pmax)          # Adjust the limit of Pi within Pmin and Pmax
    
    Ptotal = np.sum(P)                   
    diff = Pd - Ptotal

    # Update Lambda using sensitivity (sum of 1/(2c))
    dPdlam = np.sum(1 / (2 * Ccoef))
    lam = lam + diff / dPdlam

print("\n--- Economic Dispatch (Without Losses) ---")
for i in range(n):
    print(f"Generator {i+1}: {P[i]:.4f} MW")
print(f"Lambda = {lam:.6f}")
print(f"Total Generation = {np.sum(P):.4f} MW, Iterations = {itr}")

# Store results for next case
P_no_loss = P.copy()
lambda_no_loss = lam


# Step 3: Lambda-Iteration WITH LOSSES
lam = lambda_no_loss  # Start from previous Lambda
P = P_no_loss.copy()
diff = 1.0
itr = 0

while abs(diff) > tol and itr < max_iter:
    itr += 1

    # Calculate loss and dPl/dPi
    Ploss = P.T @ (B @ P)
    dPloss_dPi = 2 * (B @ P)

    # Coordination equation: Lambda(1 - dPloss/dPi) = Bi + 2CiPi
    P_new = (lam * (1 - dPloss_dPi) - Bcoef) / (2 * Ccoef)
    P_new = np.clip(P_new, Pmin, Pmax)

    Ploss_new = P_new.T @ (B @ P_new)
    Ptotal = np.sum(P_new)
    diff = Pd + Ploss_new - Ptotal

    # dP/dLambda for unsaturated generators
    dPdlam = np.sum((1 - dPloss_dPi) / (2 * Ccoef))

    lam = lam + diff / dPdlam
    P = P_new.copy()

print("\n--- Economic Dispatch (With Losses) ---")
for i in range(n):
    print(f"Generator {i+1}: {P[i]:.4f} MW")

Ploss_final = P.T @ (B @ P)
Pgen_total = np.sum(P)
Psupplied = Pgen_total - Ploss_final
Cost = np.sum(A + Bcoef*P + Ccoef * P ** 2)

print(f"\nFinal Lambda = {lam:.6f}")
print(f"Total Generation = {Pgen_total:.4f} MW")
print(f"Total Losses     = {Ploss_final:.6f} MW")
print(f"Power Supplied   = {Psupplied:.4f} MW (Demand = {Pd} MW)")
print(f"No. of iterations = {itr}")
print("The Overall Cost = ", Cost)
